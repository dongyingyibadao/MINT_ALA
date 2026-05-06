"""
BGE Embedding Similarity Analysis
===================================
Visualise the text-embedding similarity matrix produced by the frozen
BGE-large-en-v1.5 encoder for:
  (a) all 40 libero training tasks
  (b) synthetic probes covering 5 linguistic phenomena

Usage:
  python -m SDAT.encoder_eval.bge_similarity \
      --task-ref  SDAT/encoder_eval/task_reference.json \
      --output-dir outputs/bge_analysis \
      --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


# ── helpers ──────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_texts(texts: List[str], tokenizer, model, device: str) -> np.ndarray:
    """Return L2-normalised mean-pooled embeddings  (N, D)."""
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=128, return_tensors="pt").to(device)
    out = model(**enc)
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
    pooled = F.normalize(pooled, dim=-1)
    return pooled.cpu().numpy()


def cosine_sim_matrix(emb: np.ndarray) -> np.ndarray:
    return emb @ emb.T


def plot_sim_matrix(sim: np.ndarray, labels: List[str], title: str,
                    save_path: str, figsize=(22, 20), fontsize=7,
                    vmin=-0.2, vmax=1.0, cmap="RdYlBu_r"):
    n = len(labels)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(sim, vmin=vmin, vmax=vmax, cmap=cmap, aspect="equal")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=fontsize, ha="center")
    ax.set_yticklabels(labels, fontsize=fontsize)

    # annotate values
    for i in range(n):
        for j in range(n):
            color = "white" if sim[i, j] > 0.85 or sim[i, j] < 0.0 else "black"
            ax.text(j, i, f"{sim[i,j]:.2f}", ha="center", va="center",
                    fontsize=max(4, 6 - n // 20), color=color)

    ax.set_title(title, fontsize=14, pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> saved {save_path}")


# ── synthetic probes for the 5 phenomena ─────────────────────────────────

PROBES = {
    # ① 名词干扰 — 同谓词不同对象（应该高相似）
    "noun_interference": [
        "pick up an apple",
        "pick up a pencil",
        "pick up the ketchup",
        "pick up the butter",
    ],
    # ② 谓词专注 — 同对象不同谓词（应该低相似）
    "verb_focus": [
        "pick up an apple",
        "place an apple on desk",
        "push an apple",
        "turn on an apple",       # 不合语义的探针
        "throw an apple",
    ],
    # ③ 语义包含 — put ≈ pick+place（应该中高相似）
    "semantic_subsumption": [
        "pick up an apple and place it on the desk",
        "put an apple on the desk",
        "put the bowl on the plate",
        "pick up the bowl and place it on the plate",
    ],
    # ④ 操作多样性 — 同谓词不同操作方式（应该高相似）
    "operation_diversity": [
        "turn on the stove",
        "turn on the light",
        "open the drawer",
        "open the door",
        "push the plate",
        "push the box",
    ],
    # ⑤ 长序列局部差异 — 共享前半段不同后半段
    "long_seq_local_diff": [
        "pick up an apple and place it on the desk",
        "pick up an apple and throw it in the bin",
        "pick up an apple and put it in the microwave",
        "pick up the bowl and place it on the plate",
        "pick up the bowl and put it on the stove",
    ],
}


# ── verb group annotation for the 40 tasks ──────────────────────────────

VERB_GROUPS = {
    "pick_up_place": list(range(20, 30)) + list(range(30, 40)),
    "put": [0, 1, 4, 5, 6, 7, 8, 10, 11, 13, 14, 17, 18],
    "turn_on": [3, 16],
    "open": [12, 19],
    "push": [15],
    "multi_step": [2, 9],  # microwave+close, book+caddy
}


def get_verb_label(task_idx: int) -> str:
    for vg, indices in VERB_GROUPS.items():
        if task_idx in indices:
            return vg
    return "other"


# ── main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-ref", default="SDAT/encoder_eval/task_reference.json")
    parser.add_argument("--output-dir", default="outputs/bge_analysis")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-name", default="BAAI/bge-large-en-v1.5")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── load model ──
    print(f"Loading {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).eval().to(args.device)

    # ── load 40 tasks ──
    with open(args.task_ref) as f:
        ref = json.load(f)
    task_indices = sorted(ref.keys(), key=int)
    task_texts = [ref[k]["task"] for k in task_indices]
    task_short = [f"[{k}] {ref[k]['task'][:55]}" for k in task_indices]

    # ── (a) 40-task similarity matrix ──
    print("\n=== 40-task similarity matrix ===")
    emb_40 = encode_texts(task_texts, tokenizer, model, args.device)
    sim_40 = cosine_sim_matrix(emb_40)

    plot_sim_matrix(sim_40, task_short,
                    "BGE-large-en-v1.5 — 40 Libero Tasks Cosine Similarity",
                    os.path.join(args.output_dir, "sim_40_tasks.png"),
                    figsize=(24, 22), fontsize=6)

    # Print verb-group stats
    print("\n--- Verb-group intra/inter similarity ---")
    verb_labels = [get_verb_label(int(k)) for k in task_indices]
    unique_vg = sorted(set(verb_labels))
    for vg in unique_vg:
        indices = [i for i, v in enumerate(verb_labels) if v == vg]
        if len(indices) < 2:
            continue
        intra_sims = []
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                intra_sims.append(sim_40[indices[i], indices[j]])
        print(f"  {vg:20s}: intra-group mean={np.mean(intra_sims):.3f}  "
              f"min={np.min(intra_sims):.3f}  max={np.max(intra_sims):.3f}  "
              f"(n_tasks={len(indices)})")

    # Inter-group
    inter_sims = []
    for i in range(len(verb_labels)):
        for j in range(i + 1, len(verb_labels)):
            if verb_labels[i] != verb_labels[j]:
                inter_sims.append(sim_40[i, j])
    print(f"  {'INTER-GROUP':20s}: mean={np.mean(inter_sims):.3f}  "
          f"min={np.min(inter_sims):.3f}  max={np.max(inter_sims):.3f}")

    # ── (b) 40-task matrix sorted by verb group ──
    sorted_idx = []
    vg_boundaries = []
    for vg in unique_vg:
        start = len(sorted_idx)
        sorted_idx.extend([i for i, v in enumerate(verb_labels) if v == vg])
        vg_boundaries.append((start, len(sorted_idx), vg))

    sim_sorted = sim_40[np.ix_(sorted_idx, sorted_idx)]
    labels_sorted = [task_short[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(24, 22))
    im = ax.imshow(sim_sorted, vmin=-0.2, vmax=1.0, cmap="RdYlBu_r", aspect="equal")
    n = len(labels_sorted)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels_sorted, rotation=90, fontsize=6, ha="center")
    ax.set_yticklabels(labels_sorted, fontsize=6)
    for i in range(n):
        for j in range(n):
            color = "white" if sim_sorted[i, j] > 0.85 or sim_sorted[i, j] < 0.0 else "black"
            ax.text(j, i, f"{sim_sorted[i,j]:.2f}", ha="center", va="center",
                    fontsize=4, color=color)
    # Draw verb-group boundaries
    for start, end, vg in vg_boundaries:
        rect = plt.Rectangle((start - 0.5, start - 0.5), end - start, end - start,
                              linewidth=2, edgecolor="lime", facecolor="none")
        ax.add_patch(rect)
        ax.text(start + 0.3, start + 0.8, vg, fontsize=7, color="lime",
                fontweight="bold", va="top")
    ax.set_title("BGE Similarity — Sorted by Verb Group", fontsize=14, pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path_sorted = os.path.join(args.output_dir, "sim_40_tasks_by_verb.png")
    fig.savefig(path_sorted, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> saved {path_sorted}")

    # ── (c) Probe matrices ──
    print("\n=== Probe similarity matrices ===")
    for probe_name, probe_texts in PROBES.items():
        print(f"\n--- {probe_name} ({len(probe_texts)} texts) ---")
        emb = encode_texts(probe_texts, tokenizer, model, args.device)
        sim = cosine_sim_matrix(emb)
        short_labels = [t[:50] for t in probe_texts]

        plot_sim_matrix(sim, short_labels,
                        f"BGE Probe: {probe_name}",
                        os.path.join(args.output_dir, f"probe_{probe_name}.png"),
                        figsize=(10, 8), fontsize=9)

        # Print pairwise
        for i in range(len(probe_texts)):
            for j in range(i + 1, len(probe_texts)):
                print(f"  {probe_texts[i][:40]:40s} <-> {probe_texts[j][:40]:40s}  sim={sim[i,j]:.4f}")

    # ── (d) Cross-analysis: probes vs 40 tasks ──
    print("\n=== Key cross-similarities (probes vs real tasks) ===")
    key_probes = [
        "put an apple on the desk",
        "pick up an apple and place it on the desk",
        "turn on the stove",
        "push the plate",
    ]
    key_real = [
        (10, "put the bowl on the plate"),
        (16, "turn on the stove"),
        (15, "push the plate to the front of the stove"),
        (20, "pick up the orange juice and place it in the basket"),
        (21, "pick up the ketchup and place it in the basket"),
    ]
    probe_emb = encode_texts(key_probes, tokenizer, model, args.device)
    real_texts = [t for _, t in key_real]
    real_emb = encode_texts(real_texts, tokenizer, model, args.device)
    cross_sim = probe_emb @ real_emb.T
    print(f"\n{'':40s}", end="")
    for _, t in key_real:
        print(f"  {t[:25]:>25s}", end="")
    print()
    for i, pt in enumerate(key_probes):
        print(f"{pt[:40]:40s}", end="")
        for j in range(len(key_real)):
            print(f"  {cross_sim[i,j]:>25.4f}", end="")
        print()

    # ── save raw data ──
    metrics = {
        "40_task_sim_matrix": sim_40.tolist(),
        "task_labels": task_short,
        "verb_labels": verb_labels,
    }
    for probe_name, probe_texts in PROBES.items():
        emb = encode_texts(probe_texts, tokenizer, model, args.device)
        sim = cosine_sim_matrix(emb)
        metrics[f"probe_{probe_name}"] = {
            "texts": probe_texts,
            "sim": sim.tolist(),
        }
    with open(os.path.join(args.output_dir, "bge_analysis.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\n  -> saved {os.path.join(args.output_dir, 'bge_analysis.json')}")
    print("\nDone!")


if __name__ == "__main__":
    main()
