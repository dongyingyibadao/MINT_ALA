"""
Encoder Latent-Space Evaluation Tool
=====================================
Evaluates a trained action encoder by visualising and quantifying
the structure of its latent embedding space.

Usage
-----
  python -m SDAT.encoder_eval.visualize \
    --ckpt /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/recon/recon_distill_anneal/2026-04-26-15-35-15/vae-ckpt-100.pth \
    --dataset-root /inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
    --comparison-json SDAT/encoder_eval/comparison_sets.json \
    --output-dir outputs/05_01_encoder_eval_recon_distill_anneal \
    --chunk-size 16 --chunk-stride 4 \
    --device cuda

The comparison JSON defines groups of tasks to compare.  See
`comparison_sets.json` for the schema.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1.  Model loading helpers
# ---------------------------------------------------------------------------

def load_encoder(ckpt_path: str, device: str = "cuda"):
    """Load the VQVAE model from a training checkpoint and return it in eval mode."""
    from omegaconf import OmegaConf
    from SDAT.model import build_vqvae_model

    ckpt_path = str(ckpt_path)
    if os.path.isdir(ckpt_path):
        ckpt_path = os.path.join(ckpt_path, "latest.pth")

    ckpt = torch.load(ckpt_path, map_location="cpu")

    # Resolve runtime config
    runtime_cfg = ckpt.get("vqvae_runtime_cfg")
    if runtime_cfg is None:
        cfg_path = os.path.join(os.path.dirname(ckpt_path), "config.yaml")
        runtime_cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)

    model_cfg = runtime_cfg.get("model_cfg", runtime_cfg)
    quant_cfg = runtime_cfg.get("quant_cfg", {})
    vae = build_vqvae_model(device=torch.device(device), **model_cfg, **quant_cfg)

    # Load weights
    trainer_state = ckpt.get("trainer", {})
    vae_sd = trainer_state.get("vae_wo_ddp", trainer_state.get("vae_ema", {}))
    if not vae_sd:
        vae_sd = ckpt  # fallback: might be a raw state_dict
    vae.load_state_dict(vae_sd, strict=False)
    vae.eval()
    vae.to(device)
    return vae


# ---------------------------------------------------------------------------
# 2.  Dataset helpers — load raw episode actions from LeRobotDataset
# ---------------------------------------------------------------------------

def load_episode_actions(
    dataset_root: str,
    episode_indices: List[int],
) -> Dict[int, np.ndarray]:
    """Load full action sequences for given episodes.

    Returns {episode_index: ndarray(L, 7)}.
    """
    import pandas as pd

    wanted = set(episode_indices)
    results: Dict[int, np.ndarray] = {}

    data_dir = os.path.join(dataset_root, "data", "chunk-000")
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".parquet"))

    for fname in files:
        if not wanted:
            break
        pq_path = os.path.join(data_dir, fname)
        # Read only episode_index first to check
        df_idx = pd.read_parquet(pq_path, columns=["episode_index"])
        local_eps = set(df_idx["episode_index"].unique().tolist())
        overlap = wanted & local_eps
        if not overlap:
            continue

        # Now read full data for matching episodes
        df = pd.read_parquet(pq_path)
        for ep_idx in overlap:
            ep_df = df[df["episode_index"] == ep_idx].sort_values("frame_index")
            if len(ep_df) == 0:
                continue
            actions = np.stack(ep_df["action"].values).astype(np.float32)
            results[ep_idx] = actions
            wanted.discard(ep_idx)

    if wanted:
        print(f"  WARNING: episodes not found in any data file: {sorted(wanted)}")
    return results


# ---------------------------------------------------------------------------
# 3.  Chunk an episode & encode
# ---------------------------------------------------------------------------

def chunk_episode(
    actions: np.ndarray,
    chunk_size: int = 16,
    chunk_stride: int = 4,
) -> np.ndarray:
    """Slide a window over (L, 7) to produce (N_chunks, chunk_size, 7)."""
    L = actions.shape[0]
    chunks = []
    for start in range(0, L - chunk_size + 1, chunk_stride):
        chunks.append(actions[start : start + chunk_size])
    if not chunks:
        # If episode shorter than chunk_size, pad
        pad = np.zeros((chunk_size, actions.shape[1]), dtype=actions.dtype)
        pad[: min(L, chunk_size)] = actions[: min(L, chunk_size)]
        chunks.append(pad)
    return np.stack(chunks)


@torch.no_grad()
def encode_chunks(
    vae,
    chunks: np.ndarray,
    device: str = "cuda",
    batch_size: int = 128,
) -> np.ndarray:
    """Encode action chunks through the encoder, return latent embeddings.

    Input chunks: (N, chunk_size, 7)
    Output: (N, D) where D = Cvae * T' (flattened latent).
    """
    all_z = []
    N = chunks.shape[0]
    for i in range(0, N, batch_size):
        batch = torch.tensor(chunks[i : i + batch_size], dtype=torch.float32, device=device)
        z = vae.encode_to_latent(batch)  # (B, Cvae, T')
        z_flat = z.reshape(z.shape[0], -1)  # (B, Cvae*T')
        all_z.append(z_flat.cpu().numpy())
    return np.concatenate(all_z, axis=0)


# ---------------------------------------------------------------------------
# 4.  Dimensionality reduction
# ---------------------------------------------------------------------------

def reduce_umap(embeddings: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1, seed: int = 42):
    try:
        import umap
    except ImportError:
        warnings.warn("umap-learn not installed; falling back to PCA for UMAP plots")
        return reduce_pca(embeddings)
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed,
                         n_components=2, metric="cosine")
    return reducer.fit_transform(embeddings)


def reduce_pca(embeddings: np.ndarray):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(embeddings)


# ---------------------------------------------------------------------------
# 5.  Plotting helpers
# ---------------------------------------------------------------------------

def plot_temporal_scatter(
    coords_2d: np.ndarray,
    labels: List[dict],
    title: str,
    save_path: str,
    method_name: str = "UMAP",
):
    """Draw a 2D scatter with temporal arrows connecting consecutive chunks
    within each episode.

    labels: list of dicts with keys 'task', 'episode', 'chunk_idx', 'progress'
    progress: float 0..1 indicating temporal position in episode
    """
    fig, ax = plt.subplots(figsize=(14, 10))

    # Unique tasks -> colors
    tasks = sorted(set(l["task"] for l in labels))
    cmap = cm.get_cmap("tab10", max(len(tasks), 10))
    task_to_color = {t: cmap(i) for i, t in enumerate(tasks)}

    # Group by (task, episode)
    groups = defaultdict(list)
    for i, lb in enumerate(labels):
        groups[(lb["task"], lb["episode"])].append(i)

    legend_handles = {}
    for (task, ep), indices in groups.items():
        indices = sorted(indices, key=lambda i: labels[i]["chunk_idx"])
        xs = coords_2d[indices, 0]
        ys = coords_2d[indices, 1]
        color = task_to_color[task]

        # Progress-based alpha: earlier chunks lighter, later chunks darker
        progresses = np.array([labels[i]["progress"] for i in indices])
        alphas = 0.3 + 0.7 * progresses

        # Plot points with varying alpha
        for j in range(len(indices)):
            ax.scatter(xs[j], ys[j], c=[color], alpha=float(alphas[j]),
                      s=30, edgecolors="none", zorder=3)

        # Draw arrows between consecutive points
        for j in range(len(indices) - 1):
            dx = xs[j + 1] - xs[j]
            dy = ys[j + 1] - ys[j]
            ax.annotate(
                "",
                xy=(xs[j + 1], ys[j + 1]),
                xytext=(xs[j], ys[j]),
                arrowprops=dict(arrowstyle="->", color=color, alpha=0.4, lw=0.8),
                zorder=2,
            )

        # Legend (one entry per task)
        short_task = task[:60] + "..." if len(task) > 60 else task
        if task not in legend_handles:
            legend_handles[task] = ax.scatter([], [], c=[color], s=40, label=f"[ep{ep}] {short_task}")

    ax.set_title(f"{title} ({method_name})", fontsize=13)
    ax.set_xlabel(f"{method_name}-1")
    ax.set_ylabel(f"{method_name}-2")
    ax.legend(loc="best", fontsize=7, markerscale=1.2, ncol=1, framealpha=0.8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> saved {save_path}")


def plot_similarity_curves(
    sim_curves: Dict[str, np.ndarray],
    title: str,
    save_path: str,
    divergence_threshold: float = 0.7,
):
    """Plot sim(t) curves for multiple pairs and mark divergence points."""
    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = cm.get_cmap("tab10", max(len(sim_curves), 10))

    divergence_points = {}
    for idx, (pair_name, curve) in enumerate(sim_curves.items()):
        color = cmap(idx)
        t = np.arange(len(curve))
        ax.plot(t, curve, color=color, label=pair_name, linewidth=1.5, alpha=0.85)

        # Find divergence point
        below = np.where(curve < divergence_threshold)[0]
        if len(below) > 0:
            div_t = int(below[0])
            divergence_points[pair_name] = div_t
            ax.axvline(x=div_t, color=color, linestyle="--", alpha=0.4, linewidth=0.8)
            ax.scatter([div_t], [curve[div_t]], color=color, s=60, zorder=5,
                      edgecolors="black", linewidths=0.5)

    ax.axhline(y=divergence_threshold, color="gray", linestyle=":", alpha=0.5,
              label=f"threshold={divergence_threshold}")
    ax.set_xlabel("Chunk index (temporal position)", fontsize=11)
    ax.set_ylabel("Cosine Similarity", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.set_ylim(-0.1, 1.05)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> saved {save_path}")
    return divergence_points


# ---------------------------------------------------------------------------
# 6.  Quantitative metrics
# ---------------------------------------------------------------------------

def compute_temporal_similarity(
    z_a: np.ndarray,
    z_b: np.ndarray,
) -> np.ndarray:
    """Compute per-chunk cosine similarity between two aligned embedding sequences.

    z_a, z_b: (N, D) — if lengths differ, truncate to the shorter one.
    Returns: (min(Na, Nb),) cosine similarity array.
    """
    L = min(len(z_a), len(z_b))
    z_a = z_a[:L]
    z_b = z_b[:L]
    # Normalize
    na = z_a / (np.linalg.norm(z_a, axis=1, keepdims=True) + 1e-8)
    nb = z_b / (np.linalg.norm(z_b, axis=1, keepdims=True) + 1e-8)
    return (na * nb).sum(axis=1)


def compute_segment_silhouette(
    embeddings: np.ndarray,
    task_labels: np.ndarray,
    n_segments: int = 3,
    chunk_counts: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Compute silhouette score per temporal segment (front / mid / tail).

    embeddings: (total_chunks, D) — concatenated across episodes
    task_labels: (total_chunks,) — integer label per chunk
    chunk_counts: [n_chunks_ep0, n_chunks_ep1, ...] — to split into segments
    """
    from sklearn.metrics import silhouette_score

    if chunk_counts is None:
        # Assume equal split
        chunk_counts = [len(embeddings)]

    seg_names = ["front", "mid", "tail"]
    results = {}

    # For each episode, split chunks into n_segments
    seg_embeds = defaultdict(list)
    seg_labels = defaultdict(list)
    offset = 0
    for n_chunks in chunk_counts:
        ep_emb = embeddings[offset : offset + n_chunks]
        ep_lab = task_labels[offset : offset + n_chunks]
        seg_size = max(1, n_chunks // n_segments)
        for s in range(n_segments):
            start = s * seg_size
            end = n_chunks if s == n_segments - 1 else (s + 1) * seg_size
            seg_embeds[seg_names[s]].append(ep_emb[start:end])
            seg_labels[seg_names[s]].append(ep_lab[start:end])
        offset += n_chunks

    for seg_name in seg_names:
        all_emb = np.concatenate(seg_embeds[seg_name], axis=0)
        all_lab = np.concatenate(seg_labels[seg_name], axis=0)
        unique_labels = np.unique(all_lab)
        if len(unique_labels) < 2 or len(all_emb) < 3:
            results[f"silhouette_{seg_name}"] = float("nan")
        else:
            results[f"silhouette_{seg_name}"] = float(silhouette_score(all_emb, all_lab, metric="cosine"))

    return results


def compute_cross_episode_dtw(
    embeddings_by_ep: Dict[int, np.ndarray],
    task_by_ep: Dict[int, str],
) -> Dict[str, float]:
    """Compute DTW distance between episodes of the same task.

    Returns per-task average DTW distance.
    """
    from scipy.spatial.distance import cdist

    task_groups = defaultdict(list)
    for ep, task in task_by_ep.items():
        if ep in embeddings_by_ep:
            task_groups[task].append(ep)

    results = {}
    for task, eps in task_groups.items():
        if len(eps) < 2:
            continue
        distances = []
        for i in range(len(eps)):
            for j in range(i + 1, len(eps)):
                z_i = embeddings_by_ep[eps[i]]
                z_j = embeddings_by_ep[eps[j]]
                d = _simple_dtw(z_i, z_j)
                distances.append(d)
        short_task = task[:50]
        results[f"dtw_{short_task}"] = float(np.mean(distances))
    return results


def _simple_dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Simplified DTW using cosine distance matrix."""
    from scipy.spatial.distance import cdist

    # Normalize
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    cost = 1.0 - (an @ bn.T)  # cosine distance

    n, m = cost.shape
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dtw[i, j] = cost[i - 1, j - 1] + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    return float(dtw[n, m]) / max(n, m)


# ---------------------------------------------------------------------------
# 7.  Main pipeline
# ---------------------------------------------------------------------------

def run_evaluation(
    ckpt_path: str,
    dataset_root: str,
    comparison_json: str,
    output_dir: str,
    chunk_size: int = 16,
    chunk_stride: int = 4,
    device: str = "cuda",
    divergence_threshold: float = 0.7,
    episodes_per_task: int = 3,
):
    os.makedirs(output_dir, exist_ok=True)

    print("[1/5] Loading encoder ...")
    vae = load_encoder(ckpt_path, device=device)

    print("[2/5] Loading comparison sets ...")
    with open(comparison_json) as f:
        comparison = json.load(f)

    # Collect all episode indices needed
    all_ep_indices = set()
    for group in comparison["groups"]:
        for entry in group["tasks"]:
            for ep in entry["episodes"]:
                all_ep_indices.add(ep)

    print(f"[3/5] Loading {len(all_ep_indices)} episodes from dataset ...")
    ep_actions = load_episode_actions(dataset_root, sorted(all_ep_indices))

    # Encode all episodes
    print("[4/5] Encoding episodes ...")
    ep_embeddings: Dict[int, np.ndarray] = {}
    ep_task_text: Dict[int, str] = {}
    for group in comparison["groups"]:
        for entry in group["tasks"]:
            for ep_idx in entry["episodes"]:
                if ep_idx not in ep_actions:
                    print(f"  WARNING: episode {ep_idx} not found, skipping")
                    continue
                actions = ep_actions[ep_idx]
                chunks = chunk_episode(actions, chunk_size=chunk_size, chunk_stride=chunk_stride)
                z = encode_chunks(vae, chunks, device=device)
                ep_embeddings[ep_idx] = z
                ep_task_text[ep_idx] = entry["task"]

    print(f"[5/5] Generating visualizations & metrics for {len(comparison['groups'])} groups ...")
    all_metrics = {}

    for g_idx, group in enumerate(comparison["groups"]):
        group_name = group["name"]
        print(f"\n=== Group {g_idx}: {group_name} ===")
        group_dir = os.path.join(output_dir, f"group_{g_idx}_{_sanitize(group_name)}")
        os.makedirs(group_dir, exist_ok=True)

        # Collect embeddings for this group
        all_z = []
        all_labels = []
        chunk_counts = []
        task_int_map = {}

        for entry in group["tasks"]:
            task = entry["task"]
            if task not in task_int_map:
                task_int_map[task] = len(task_int_map)
            tid = task_int_map[task]

            for ep_idx in entry["episodes"]:
                if ep_idx not in ep_embeddings:
                    continue
                z = ep_embeddings[ep_idx]
                n_chunks = z.shape[0]
                chunk_counts.append(n_chunks)
                all_z.append(z)
                for c in range(n_chunks):
                    all_labels.append({
                        "task": task,
                        "episode": ep_idx,
                        "chunk_idx": c,
                        "progress": c / max(n_chunks - 1, 1),
                        "task_int": tid,
                    })

        if not all_z:
            print(f"  No data for group {group_name}, skipping")
            continue

        embeddings_cat = np.concatenate(all_z, axis=0)
        task_int_labels = np.array([lb["task_int"] for lb in all_labels])

        # --- 5a: UMAP + PCA scatter ---
        print("  Computing UMAP ...")
        umap_coords = reduce_umap(embeddings_cat)
        plot_temporal_scatter(
            umap_coords, all_labels,
            title=f"{group_name}",
            save_path=os.path.join(group_dir, "umap_temporal.png"),
            method_name="UMAP",
        )

        print("  Computing PCA ...")
        pca_coords = reduce_pca(embeddings_cat)
        plot_temporal_scatter(
            pca_coords, all_labels,
            title=f"{group_name}",
            save_path=os.path.join(group_dir, "pca_temporal.png"),
            method_name="PCA",
        )

        # --- 5b: Similarity curves ---
        sim_curves = {}
        tasks_list = group["tasks"]
        for i in range(len(tasks_list)):
            for j in range(i + 1, len(tasks_list)):
                ta = tasks_list[i]
                tb = tasks_list[j]
                # Use first episode from each
                ep_a = [e for e in ta["episodes"] if e in ep_embeddings]
                ep_b = [e for e in tb["episodes"] if e in ep_embeddings]
                if not ep_a or not ep_b:
                    continue
                z_a = ep_embeddings[ep_a[0]]
                z_b = ep_embeddings[ep_b[0]]
                sim = compute_temporal_similarity(z_a, z_b)
                short_a = ta["task"][:30]
                short_b = tb["task"][:30]
                pair_name = f"{short_a} vs {short_b}"
                sim_curves[pair_name] = sim

        if sim_curves:
            div_points = plot_similarity_curves(
                sim_curves,
                title=f"Temporal Similarity — {group_name}",
                save_path=os.path.join(group_dir, "similarity_curves.png"),
                divergence_threshold=divergence_threshold,
            )
            all_metrics[f"{group_name}/divergence_points"] = div_points
            all_metrics[f"{group_name}/similarity_stats"] = {
                k: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                for k, v in sim_curves.items()
            }

        # --- 5c: Silhouette by segment ---
        sil = compute_segment_silhouette(
            embeddings_cat, task_int_labels, n_segments=3, chunk_counts=chunk_counts,
        )
        all_metrics[f"{group_name}/silhouette"] = sil
        print(f"  Silhouette: {sil}")

        # --- 5d: Cross-episode DTW ---
        group_ep_embeddings = {
            ep: ep_embeddings[ep]
            for entry in group["tasks"]
            for ep in entry["episodes"]
            if ep in ep_embeddings
        }
        group_ep_tasks = {
            ep: entry["task"]
            for entry in group["tasks"]
            for ep in entry["episodes"]
            if ep in ep_embeddings
        }
        dtw_metrics = compute_cross_episode_dtw(group_ep_embeddings, group_ep_tasks)
        all_metrics[f"{group_name}/dtw"] = dtw_metrics
        print(f"  DTW: {dtw_metrics}")

    # Save metrics
    metrics_path = os.path.join(output_dir, "metrics_summary.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nAll metrics saved to {metrics_path}")


def _sanitize(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:50]


# ---------------------------------------------------------------------------
# 8.  CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Encoder latent-space evaluation")
    parser.add_argument("--ckpt", required=True, help="Path to VQ-VAE checkpoint (.pth or dir)")
    parser.add_argument("--dataset-root", required=True, help="LeRobot dataset root")
    parser.add_argument("--comparison-json", required=True, help="Comparison set JSON")
    parser.add_argument("--output-dir", default="outputs/encoder_eval", help="Output directory")
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--chunk-stride", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--divergence-threshold", type=float, default=0.7)
    parser.add_argument("--episodes-per-task", type=int, default=3)
    args = parser.parse_args()

    run_evaluation(
        ckpt_path=args.ckpt,
        dataset_root=args.dataset_root,
        comparison_json=args.comparison_json,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        chunk_stride=args.chunk_stride,
        device=args.device,
        divergence_threshold=args.divergence_threshold,
        episodes_per_task=args.episodes_per_task,
    )


if __name__ == "__main__":
    main()
