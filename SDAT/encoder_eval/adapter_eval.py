"""
VerbAwareTextAdapter Evaluation
=================================
对训练后的 VerbAwareTextAdapter 进行语言侧诊断，与纯冻结 BGE 基线对比，
衡量 adapter 对谓词、名词、时序等语言现象的敏感性改善情况。

Workflow:
  BGE (frozen) → token_hidden_states
    ├─ [Baseline]  mean-pool   → 1024-d embedding
    └─ [Adapter]   VerbAwareTextAdapter (attention-pool) → 1024-d embedding

四类输出：
  1. 40 libero 任务相似度矩阵（按谓词组排列）
  2. 5 类语言探针相似度矩阵（noun_interference / verb_focus / ...）
  3. 谓词组内/组间 gap 数值对比表
  4. 差分热图（Adapter - BGE），直观显示哪些 task pair 相似度发生了变化

Usage:
  cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT

  python -m SDAT.encoder_eval.adapter_eval \
    --adapter-ckpt /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/align/verbswap_adapter_noprior/2026-04-28-05-31-54/text-adapter-ckpt-300.pth \
    --task-ref     SDAT/encoder_eval/task_reference.json \
    --output-dir   outputs/05_01_adapter_eval_verbswap \
    --device       cuda

可追加 --no-baseline 跳过纯 BGE 基线（节省时间）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


# ---------------------------------------------------------------------------
# 0. Shared probe + verb-group data (mirrors bge_similarity.py)
# ---------------------------------------------------------------------------

PROBES: Dict[str, List[str]] = {
    # ① 名词干扰 — 同谓词不同对象（应高相似；期望 adapter ≥ baseline）
    "noun_interference": [
        "pick up an apple",
        "pick up a pencil",
        "pick up the ketchup",
        "pick up the butter",
    ],
    # ② 谓词专注 — 同对象不同谓词（应低相似；期望 adapter 更低）
    "verb_focus": [
        "pick up an apple",
        "place an apple on desk",
        "push an apple",
        "turn on an apple",
        "throw an apple",
    ],
    # ③ 语义包含 — put ≈ pick+place（应中高相似）
    "semantic_subsumption": [
        "pick up an apple and place it on the desk",
        "put an apple on the desk",
        "put the bowl on the plate",
        "pick up the bowl and place it on the plate",
    ],
    # ④ 操作多样性 — 同谓词不同目标（应高相似）
    "operation_diversity": [
        "turn on the stove",
        "turn on the light",
        "open the drawer",
        "open the door",
        "push the plate",
        "push the box",
    ],
    # ⑤ 长序列局部差异 — 共享前半段不同后半段（应能区分）
    "long_seq_local_diff": [
        "pick up an apple and place it on the desk",
        "pick up an apple and throw it in the bin",
        "pick up an apple and put it in the microwave",
        "pick up the bowl and place it on the plate",
        "pick up the bowl and put it on the stove",
    ],
}

VERB_GROUPS: Dict[str, List[int]] = {
    "pick_up_place": list(range(20, 40)),
    "put":           [0, 1, 4, 5, 6, 7, 8, 10, 11, 13, 14, 17, 18],
    "turn_on":       [3, 16],
    "open":          [12, 19],
    "push":          [15],
    "multi_step":    [2, 9],
}

def get_verb_label(task_idx: int) -> str:
    for vg, indices in VERB_GROUPS.items():
        if task_idx in indices:
            return vg
    return "other"


# ---------------------------------------------------------------------------
# 1. VerbAwareTextAdapter (standalone copy — avoids importing full VQVAE)
# ---------------------------------------------------------------------------

class VerbAwareTextAdapter(nn.Module):
    def __init__(self, hidden_dim: int = 1024, bottleneck_dim: int = 128) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, hidden_dim)
        self.attn_query = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.scale = hidden_dim ** -0.5

    @torch.no_grad()
    def forward(
        self,
        tokens: torch.Tensor,  # (B, L, H)
        mask: torch.Tensor,    # (B, L) bool True=valid
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = self.up(F.gelu(self.down(self.ln(tokens))))
        adapted = tokens + residual
        q = self.attn_query.expand(tokens.shape[0], 1, -1)
        attn = (q @ adapted.transpose(-1, -2)) * self.scale
        attn = attn.masked_fill(~mask.unsqueeze(1), float("-inf"))
        attn_w = torch.nan_to_num(attn.softmax(dim=-1), nan=0.0)
        pooled = (attn_w @ adapted).squeeze(1)
        return adapted, pooled


# ---------------------------------------------------------------------------
# 2. Encoding helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_baseline(
    texts: List[str],
    tokenizer,
    bge_model: nn.Module,
    device: str,
    max_length: int = 128,
) -> np.ndarray:
    """Frozen BGE mean-pool embeddings, L2-normalised. Shape (N, H)."""
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
    out = bge_model(**enc)
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
    return F.normalize(pooled, dim=-1).cpu().numpy()


@torch.no_grad()
def encode_with_adapter(
    texts: List[str],
    tokenizer,
    bge_model: nn.Module,
    adapter: VerbAwareTextAdapter,
    device: str,
    max_length: int = 128,
) -> np.ndarray:
    """BGE + VerbAwareTextAdapter attention-pool embeddings, L2-normalised. Shape (N, H)."""
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
    out = bge_model(**enc)
    tokens = out.last_hidden_state                            # (B, L, H)
    mask = enc["attention_mask"].bool()                       # (B, L)
    _, pooled = adapter(tokens, mask)                         # (B, H)
    return F.normalize(pooled, dim=-1).cpu().numpy()


def cosine_sim_matrix(emb: np.ndarray) -> np.ndarray:
    return emb @ emb.T


# ---------------------------------------------------------------------------
# 3. Plotting helpers
# ---------------------------------------------------------------------------

def _plot_sim(
    sim: np.ndarray,
    labels: List[str],
    title: str,
    save_path: str,
    figsize=(14, 12),
    fontsize=7,
    vmin=-0.2,
    vmax=1.0,
    cmap="RdYlBu_r",
    boundaries: Optional[List[Tuple[int, int, str]]] = None,
):
    n = len(labels)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(sim, vmin=vmin, vmax=vmax, cmap=cmap, aspect="equal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=fontsize, ha="center")
    ax.set_yticklabels(labels, fontsize=fontsize)
    for i in range(n):
        for j in range(n):
            c = "white" if sim[i, j] > 0.85 or sim[i, j] < 0.0 else "black"
            ax.text(j, i, f"{sim[i,j]:.2f}", ha="center", va="center",
                    fontsize=max(4, 6 - n // 20), color=c)
    if boundaries:
        for start, end, label in boundaries:
            rect = plt.Rectangle((start - 0.5, start - 0.5), end - start, end - start,
                                  linewidth=2, edgecolor="lime", facecolor="none")
            ax.add_patch(rect)
            ax.text(start + 0.3, start + 0.8, label, fontsize=7, color="lime",
                    fontweight="bold", va="top")
    ax.set_title(title, fontsize=12, pad=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {save_path}")


def _plot_diff(
    diff: np.ndarray,
    labels: List[str],
    title: str,
    save_path: str,
    figsize=(14, 12),
    fontsize=7,
):
    """差分热图：蓝=adapter 相似度下降（好的谓词分离），红=adapter 相似度上升。"""
    n = len(labels)
    vabs = max(abs(diff.max()), abs(diff.min()), 0.01)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(diff, vmin=-vabs, vmax=vabs, cmap="coolwarm", aspect="equal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=fontsize, ha="center")
    ax.set_yticklabels(labels, fontsize=fontsize)
    for i in range(n):
        for j in range(n):
            c = "white" if abs(diff[i, j]) > 0.6 * vabs else "black"
            ax.text(j, i, f"{diff[i,j]:+.2f}", ha="center", va="center",
                    fontsize=max(4, 6 - n // 20), color=c)
    ax.set_title(title, fontsize=12, pad=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {save_path}")


def _side_by_side(
    sim_a: np.ndarray,
    sim_b: np.ndarray,
    labels: List[str],
    title_a: str,
    title_b: str,
    save_path: str,
    fontsize=6,
):
    n = len(labels)
    fig, axes = plt.subplots(1, 2, figsize=(28, 12))
    for ax, sim, title in zip(axes, [sim_a, sim_b], [title_a, title_b]):
        im = ax.imshow(sim, vmin=-0.2, vmax=1.0, cmap="RdYlBu_r", aspect="equal")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=fontsize, ha="center")
        ax.set_yticklabels(labels, fontsize=fontsize)
        for i in range(n):
            for j in range(n):
                c = "white" if sim[i, j] > 0.85 or sim[i, j] < 0.0 else "black"
                ax.text(j, i, f"{sim[i,j]:.2f}", ha="center", va="center",
                        fontsize=max(3, 5 - n // 20), color=c)
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {save_path}")


# ---------------------------------------------------------------------------
# 4. Metric helpers
# ---------------------------------------------------------------------------

def verb_group_stats(sim: np.ndarray, verb_labels: List[str]) -> Dict:
    unique_vg = sorted(set(verb_labels))
    stats = {}
    for vg in unique_vg:
        indices = [i for i, v in enumerate(verb_labels) if v == vg]
        if len(indices) < 2:
            continue
        intra = [sim[i, j] for i in range(len(indices))
                             for j in range(i + 1, len(indices))]
        stats[vg] = dict(intra_mean=float(np.mean(intra)),
                         intra_min=float(np.min(intra)),
                         intra_max=float(np.max(intra)),
                         n_tasks=len(indices))
    inter = [sim[i, j]
             for i in range(len(verb_labels))
             for j in range(i + 1, len(verb_labels))
             if verb_labels[i] != verb_labels[j]]
    stats["__inter__"] = dict(inter_mean=float(np.mean(inter)),
                               inter_min=float(np.min(inter)),
                               inter_max=float(np.max(inter)))
    return stats


def print_stats_comparison(stats_base: Dict, stats_adap: Dict, label: str = ""):
    header = f"\n{'':22s}  {'BGE baseline':>14s}  {'+ Adapter':>12s}  {'Δ':>8s}"
    print(f"\n{'─'*60}")
    if label:
        print(f"  {label}")
    print(header)
    all_keys = sorted(k for k in stats_base if not k.startswith("__"))
    for k in all_keys:
        if k not in stats_adap:
            continue
        b = stats_base[k]["intra_mean"]
        a = stats_adap[k]["intra_mean"]
        print(f"  intra({k:18s})  {b:14.4f}  {a:12.4f}  {a-b:+8.4f}")
    b_i = stats_base["__inter__"]["inter_mean"]
    a_i = stats_adap["__inter__"]["inter_mean"]
    print(f"  {'INTER-GROUP':22s}  {b_i:14.4f}  {a_i:12.4f}  {a_i-b_i:+8.4f}")
    # verb gap = mean(intra) - inter
    b_intra_avg = np.mean([v["intra_mean"] for k, v in stats_base.items()
                           if not k.startswith("__")])
    a_intra_avg = np.mean([v["intra_mean"] for k, v in stats_adap.items()
                           if not k.startswith("__")])
    gap_b = b_intra_avg - b_i
    gap_a = a_intra_avg - a_i
    print(f"  {'VERB-GROUP GAP':22s}  {gap_b:14.4f}  {gap_a:12.4f}  {gap_a-gap_b:+8.4f}")
    print(f"{'─'*60}")


def print_probe_comparison(probe_name: str, texts: List[str],
                           sim_b: np.ndarray, sim_a: np.ndarray):
    print(f"\n  [{probe_name}]")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            delta = sim_a[i, j] - sim_b[i, j]
            tag = "↑" if delta > 0.01 else ("↓" if delta < -0.01 else " ")
            print(f"    {texts[i][:35]:35s} <-> {texts[j][:35]:35s}  "
                  f"base={sim_b[i,j]:.4f}  adap={sim_a[i,j]:.4f}  {tag}{delta:+.4f}")


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate VerbAwareTextAdapter vs frozen BGE baseline."
    )
    parser.add_argument("--adapter-ckpt", required=True,
                        help="Path to text-adapter-ckpt-N.pth")
    parser.add_argument("--task-ref", default="SDAT/encoder_eval/task_reference.json")
    parser.add_argument("--output-dir", default="outputs/adapter_eval")
    parser.add_argument("--model-name", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--no-baseline", action="store_true",
                        help="Skip pure-BGE baseline (only run adapter)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    # ── load BGE ──
    print(f"Loading {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    bge = AutoModel.from_pretrained(args.model_name).eval().to(device)
    for p in bge.parameters():
        p.requires_grad_(False)

    # ── load adapter ──
    print(f"Loading adapter from {args.adapter_ckpt} ...")
    sd = torch.load(args.adapter_ckpt, map_location="cpu")
    bottleneck_dim = sd.get("align_text_adapter_bottleneck_dim", 128)
    hidden_dim = next(iter(sd["text_adapter"].values())).shape[-1]
    # Resolve hidden_dim from ln.weight shape
    hidden_dim = sd["text_adapter"]["ln.weight"].shape[0]
    adapter = VerbAwareTextAdapter(hidden_dim=hidden_dim,
                                   bottleneck_dim=bottleneck_dim).eval().to(device)
    adapter.load_state_dict(sd["text_adapter"])
    print(f"  adapter hidden_dim={hidden_dim}, bottleneck_dim={bottleneck_dim}")
    print(f"  text_proj: {sd['text_proj']['weight'].shape}")

    # ── load 40 tasks ──
    with open(args.task_ref) as f:
        ref = json.load(f)
    task_indices = sorted(ref.keys(), key=int)
    task_texts = [ref[k]["task"] for k in task_indices]
    task_short = [f"[{k}] {ref[k]['task'][:50]}" for k in task_indices]
    verb_labels = [get_verb_label(int(k)) for k in task_indices]

    # Sorted order by verb group
    unique_vg = sorted(set(verb_labels))
    sorted_idx = []
    boundaries = []
    for vg in unique_vg:
        start = len(sorted_idx)
        sorted_idx.extend([i for i, v in enumerate(verb_labels) if v == vg])
        boundaries.append((start, len(sorted_idx), vg))
    labels_sorted = [task_short[i] for i in sorted_idx]
    vl_sorted = [verb_labels[i] for i in sorted_idx]
    texts_sorted = [task_texts[i] for i in sorted_idx]

    # ── encode ──
    print("\nEncoding 40 tasks ...")
    emb_adap = encode_with_adapter(texts_sorted, tokenizer, bge, adapter, device,
                                   max_length=args.max_length)
    sim_adap = cosine_sim_matrix(emb_adap)

    if not args.no_baseline:
        emb_base = encode_baseline(texts_sorted, tokenizer, bge, device,
                                   max_length=args.max_length)
        sim_base = cosine_sim_matrix(emb_base)

    # ── 40-task plots ──
    print("\n=== 40-task similarity matrix ===")
    _plot_sim(sim_adap, labels_sorted,
              "BGE + VerbAwareTextAdapter — 40 Libero Tasks (sorted by verb)",
              os.path.join(args.output_dir, "sim_40_adapter_by_verb.png"),
              figsize=(26, 24), fontsize=6, boundaries=boundaries)

    if not args.no_baseline:
        _plot_sim(sim_base, labels_sorted,
                  "BGE Baseline — 40 Libero Tasks (sorted by verb)",
                  os.path.join(args.output_dir, "sim_40_baseline_by_verb.png"),
                  figsize=(26, 24), fontsize=6, boundaries=boundaries)

        _side_by_side(sim_base, sim_adap, labels_sorted,
                      "BGE Baseline", "BGE + Adapter",
                      os.path.join(args.output_dir, "sim_40_side_by_side.png"))

        diff = sim_adap - sim_base
        _plot_diff(diff, labels_sorted,
                   "Δ Similarity (Adapter − Baseline)  blue=↓ red=↑",
                   os.path.join(args.output_dir, "sim_40_diff.png"),
                   figsize=(26, 24), fontsize=6)

    # ── verb-group gap stats ──
    print("\n=== Verb-group intra/inter stats ===")
    stats_adap = verb_group_stats(sim_adap, vl_sorted)
    if not args.no_baseline:
        stats_base = verb_group_stats(sim_base, vl_sorted)
        print_stats_comparison(stats_base, stats_adap, "40-task verb-group gap")
    else:
        print(f"\n{'':22s}  {'Adapter':>12s}")
        for k, v in stats_adap.items():
            if k.startswith("__"):
                continue
            print(f"  intra({k:18s})  {v['intra_mean']:12.4f}")
        print(f"  {'INTER-GROUP':22s}  {stats_adap['__inter__']['inter_mean']:12.4f}")

    # ── probes ──
    print("\n=== Probe similarity matrices ===")
    for probe_name, probe_texts in PROBES.items():
        print(f"\n--- {probe_name} ---")
        emb_pa = encode_with_adapter(probe_texts, tokenizer, bge, adapter, device,
                                     max_length=args.max_length)
        sim_pa = cosine_sim_matrix(emb_pa)
        short = [t[:45] for t in probe_texts]

        _plot_sim(sim_pa, short, f"Adapter  Probe: {probe_name}",
                  os.path.join(args.output_dir, f"probe_adapter_{probe_name}.png"),
                  figsize=(10, 8), fontsize=9)

        if not args.no_baseline:
            emb_pb = encode_baseline(probe_texts, tokenizer, bge, device,
                                     max_length=args.max_length)
            sim_pb = cosine_sim_matrix(emb_pb)
            _plot_sim(sim_pb, short, f"Baseline  Probe: {probe_name}",
                      os.path.join(args.output_dir, f"probe_baseline_{probe_name}.png"),
                      figsize=(10, 8), fontsize=9)
            _plot_diff(sim_pa - sim_pb, short,
                       f"Δ Probe: {probe_name}",
                       os.path.join(args.output_dir, f"probe_diff_{probe_name}.png"),
                       figsize=(10, 8), fontsize=9)
            print_probe_comparison(probe_name, probe_texts, sim_pb, sim_pa)

    # ── save JSON report ──
    report = {
        "adapter_ckpt": str(args.adapter_ckpt),
        "model_name": args.model_name,
        "hidden_dim": int(hidden_dim),
        "bottleneck_dim": int(bottleneck_dim),
        "adapter_stats_40task": stats_adap,
    }
    if not args.no_baseline:
        report["baseline_stats_40task"] = stats_base  # type: ignore[possibly-undefined]
        gap_b = np.mean([v["intra_mean"] for k, v in stats_base.items()
                         if not k.startswith("__")]) - stats_base["__inter__"]["inter_mean"]
        gap_a = np.mean([v["intra_mean"] for k, v in stats_adap.items()
                         if not k.startswith("__")]) - stats_adap["__inter__"]["inter_mean"]
        report["verb_gap_baseline"] = float(gap_b)
        report["verb_gap_adapter"] = float(gap_a)
        report["verb_gap_improvement"] = float(gap_a - gap_b)

    report_path = os.path.join(args.output_dir, "adapter_eval_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[report] {report_path}")
    print("[done]")


if __name__ == "__main__":
    main()
