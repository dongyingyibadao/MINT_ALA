"""
Verb-Prior Similarity Probe
============================
针对 comparison_sets.json 中每个对比任务组，可视化：
  1. 显式 verb 向量余弦相似度热力图（verb prior 的实际信号）
  2. 冻结 BGE 全局相似度热力图（对比基准）
  3. 线性混合相似度热力图：α·S_verb + (1-α)·S_BGE（对角线恒为 1）
  4. 差分热力图（verb - BGE），直观显示 verb prior 改变了哪些 task pair

注：这里的混合是对余弦相似度矩阵的直接线性插值，对角线恒 = 1，
与训练时基于 softmax 的 soft-target 不同（softmax 版对角线 < 1）。

对每个 group 输出一个并排 2×2 图。

Usage:
  cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT

  python -m SDAT.encoder_eval.verb_sim_probe \\
    --verb-file  SDAT/encoder_eval/verb_groups.json \\
    --comp-json  SDAT/encoder_eval/comparison_sets.json \\
    --output-dir outputs/verb_sim_probe \\
    --device     cuda

可选参数：
  --alpha 0.6            verb prior 混合权重（默认 0.6，与 verb_adapter_run1 一致）
  --alpha 0.6            verb prior 混合权重（默认 0.6，与 verb_adapter_run1 一致）
  --model-name BAAI/bge-large-en-v1.5
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Verb vector builder (replicates VQVAE._load_verb_table logic exactly)
# ---------------------------------------------------------------------------

def load_verb_table(verb_file: str) -> Tuple[List[str], Dict[str, torch.Tensor]]:
    """Return (atomic_verbs, {task_text -> bool_vec})."""
    with open(verb_file) as f:
        data = json.load(f)

    vocab = list(data["atomic_verbs"])
    vocab_idx = {v: i for i, v in enumerate(vocab)}
    V = len(vocab)

    subsumption_map: Dict[str, List[str]] = {}
    for entry in data.get("subsumption", []):
        subsumption_map[entry["short_verb"]] = entry["equivalent_to"]

    task_vecs: Dict[str, torch.Tensor] = {}
    for task_text, verbs in data.get("task_verbs", {}).items():
        vec = torch.zeros(V, dtype=torch.float32)
        for v in verbs:
            for ev in subsumption_map.get(v, [v]):
                idx = vocab_idx.get(ev)
                if idx is not None:
                    vec[idx] = 1.0
        task_vecs[task_text] = vec

    return vocab, task_vecs


def verb_sim_matrix(
    texts: List[str],
    task_vecs: Dict[str, torch.Tensor],
    vocab: List[str],
) -> Tuple[np.ndarray, Dict[str, List[str]]]:
    """Return (N×N cosine-sim matrix, {text: active_verbs})."""
    V = len(vocab)
    vecs = torch.zeros(len(texts), V)
    active: Dict[str, List[str]] = {}
    for i, t in enumerate(texts):
        if t in task_vecs:
            vecs[i] = task_vecs[t]
            active[t] = [vocab[j] for j in range(V) if task_vecs[t][j] > 0]
        else:
            active[t] = ["<unknown>"]
    norms = vecs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    sim = (vecs / norms) @ (vecs / norms).T
    return sim.numpy(), active


# ---------------------------------------------------------------------------
# 2. BGE encoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def bge_sim_matrix(
    texts: List[str],
    tokenizer,
    model,
    device: str,
    max_length: int = 128,
) -> np.ndarray:
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
    out = model(**enc)
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
    pooled = F.normalize(pooled, dim=-1)
    sim = pooled @ pooled.T
    return sim.cpu().numpy()


# ---Linear similarity mix  α·S_verb + (1-α)·S_BGE
# ---------------------------------------------------------------------------

def linear_mix_matrix(
    sim_verb: np.ndarray,
    sim_bge: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Direct linear interpolation of cosine similarity matrices.

    Diagonal is always 1.0 (self-similarity preserved).
    This is NOT the softmax-based soft-target used during training;
    it is the raw similarity signal to help you inspect the mix intuitively.
    """
    return (1.0 - alpha) * sim_bge + alpha * sim_verb
    return (1.0 - alpha) * sim_bge + alpha * sim_verb


# ---------------------------------------------------------------------------
# 4. Plotting
# ---------------------------------------------------------------------------

def _plot_single(
    ax: plt.Axes,
    mat: np.ndarray,
    labels: List[str],
    title: str,
    vmin: float = -0.2,
    vmax: float = 1.0,
    cmap: str = "RdYlBu_r",
    fontsize: int = 7,
):
    n = len(labels)
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap, aspect="equal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=fontsize)
    ax.set_yticklabels(labels, fontsize=fontsize)
    for i in range(n):
        for j in range(n):
            c = "white" if mat[i, j] > 0.85 or mat[i, j] < 0.0 else "black"
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    fontsize=max(5, 8 - n // 3), color=c)
    ax.set_title(title, fontsize=9, pad=6)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_group(
    group_name: str,
    group_desc: str,
    tasks: List[str],
    active_verbs: Dict[str, List[str]],
    vocab: List[str],
    sim_verb: np.ndarray,
    sim_bge: np.ndarray,
    sim_mix: np.ndarray,
    alpha: float,
    save_path: str,
):
    # Short labels: wrap task text + show active verbs
    labels = []
    for t in tasks:
        verbs_str = "+".join(active_verbs.get(t, ["?"]))
        short = t[:40] + ("…" if len(t) > 40 else "")
        labels.append(f"{short}\n[{verbs_str}]")

    diff = sim_verb - sim_bge

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle(f"{group_name}\n{group_desc}", fontsize=10, y=1.01)

    _plot_single(axes[0, 0], sim_verb, labels,
                 "Verb-vector similarity\n(atomic verb cosine sim)", fontsize=7)
    _plot_single(axes[0, 1], sim_bge, labels,
                 "BGE baseline similarity\n(frozen mean-pool cosine sim)", fontsize=7)
    _plot_single(axes[1, 0], sim_mix, labels,
                 f"Linear mix  α·verb + (1-α)·BGE  [α={alpha}]\n(对角线恒为 1；直接插值，非 softmax)",
                 vmin=-0.2, vmax=1.0, cmap="RdYlBu_r", fontsize=7)
    # diff: blue=verb lower than BGE, red=verb higher than BGE
    vabs = max(abs(diff.max()), abs(diff.min()), 0.01)
    _plot_single(axes[1, 1], diff, labels,
                 "Δ = Verb − BGE\nblue: verb↓ (noun-dominated)  red: verb↑ (verb-aligned)",
                 vmin=-vabs, vmax=vabs, cmap="coolwarm", fontsize=7)

    # Print vocab reference
    fig.text(0.01, -0.01,
             f"Atomic verb vocab (dim order): {vocab}",
             fontsize=7, ha="left", va="top", color="#444")

    fig.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {save_path}")


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Visualise verb-prior similarity for comparison task groups."
    )
    parser.add_argument("--verb-file", default="SDAT/encoder_eval/verb_groups.json")
    parser.add_argument("--comp-json", default="SDAT/encoder_eval/comparison_sets.json")
    parser.add_argument("--output-dir", default="outputs/verb_sim_probe")
    parser.add_argument("--model-name", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--alpha", type=float, default=0.6,
                        help="verb prior mixing weight (default: 0.6)")
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── load verb table ──
    print(f"Loading verb table from {args.verb_file} ...")
    vocab, task_vecs = load_verb_table(args.verb_file)
    print(f"  atomic_verbs ({len(vocab)}): {vocab}")
    print(f"  task entries: {len(task_vecs)}")

    # ── load BGE ──
    print(f"\nLoading {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    bge = AutoModel.from_pretrained(args.model_name).eval().to(args.device)
    for p in bge.parameters():
        p.requires_grad_(False)

    # ── load comparison sets ──
    with open(args.comp_json) as f:
        comp = json.load(f)

    all_tasks_info: List[Dict] = []  # for global summary

    for group in comp["groups"]:
        gname = group["name"]
        gdesc = group.get("description", "")
        tasks = [t["task"] for t in group["tasks"]]

        print(f"\n{'─'*60}")
        print(f"[{gname}]  {gdesc[:80]}")

        # verb sim
        sim_v, active_verbs = verb_sim_matrix(tasks, task_vecs, vocab)

        # BGE sim
        sim_b = bge_sim_matrix(tasks, tokenizer, bge, args.device, args.max_length)

        # Linear mix
        sim_s = linear_mix_matrix(sim_v, sim_b, args.alpha)

        for t in tasks:
            vstr = "+".join(active_verbs.get(t, ["?"]))
            known = "(known)" if t in task_vecs else "(UNKNOWN - zero vec)"
            print(f"  {t[:50]:<50}  [{vstr}] {known}")

        print(f"\n  Pairwise similarities:")
        print(f"  {'pair':<70}  {'verb':>6}  {'BGE':>6}  {'mix':>6}  {'Δ':>7}")
        for i in range(len(tasks)):
            for j in range(i + 1, len(tasks)):
                t1 = tasks[i][:32]
                t2 = tasks[j][:32]
                v = sim_v[i, j]
                b = sim_b[i, j]
                s = sim_s[i, j]
                d = v - b
                flag = "↑ verb>BGE" if d > 0.05 else ("↓ verb<BGE" if d < -0.05 else "≈")
                print(f"  {t1:<33} / {t2:<33}  {v:6.3f}  {b:6.3f}  {s:6.3f}  {d:+7.3f} {flag}")

        # Plot
        save_path = os.path.join(args.output_dir, f"{gname}.png")
        plot_group(gname, gdesc, tasks, active_verbs, vocab,
                   sim_v, sim_b, sim_s, args.alpha, save_path)

        all_tasks_info.append({
            "group": gname,
            "tasks": tasks,
            "active_verbs": active_verbs,
            "sim_verb": sim_v.tolist(),
            "sim_bge": sim_b.tolist(),
        })

    # ── global summary: how many tasks are unknown in verb table? ──
    print(f"\n{'═'*60}")
    all_t = [t for g in all_tasks_info for t in g["tasks"]]
    unknown = [t for t in all_t if t not in task_vecs]
    if unknown:
        print(f"  WARNING: {len(unknown)} tasks have no verb table entry (zero vectors):")
        for t in sorted(set(unknown)):
            print(f"    - {t}")
    else:
        print(f"  All {len(set(all_t))} unique tasks found in verb table. ✓")

    # ── save JSON ──
    report_path = os.path.join(args.output_dir, "verb_sim_probe_report.json")
    with open(report_path, "w") as f:
        json.dump({
            "vocab": vocab,
            "alpha": args.alpha,
            "groups": all_tasks_info,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n[report] {report_path}")
    print("[done]")


if __name__ == "__main__":
    main()
