from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TaskSample:
    uid: str
    text: str
    group_id: str
    object_label: str
    action_label: str
    prefix_char_end: Optional[int] = None
    diverge_char_start: Optional[int] = None


@dataclass
class SampleFeatures:
    token_embeddings: torch.Tensor  # [L, D]
    token_strings: List[str]
    token_offsets: List[Tuple[int, int]]
    global_embedding: torch.Tensor  # [D]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen language encoder quality for SDAT alignment.",
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default="SDAT/language_encoder_eval/data/sample_tasks.jsonl",
        help="JSONL file with task texts and labels.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/language_encoder_eval",
        help="Directory to save plots and reports.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="BAAI/bge-large-en-v1.5",
        help="HuggingFace text encoder model.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--soft-label-temperature", type=float, default=0.07)
    parser.add_argument("--num-heatmap-pairs", type=int, default=8)
    parser.add_argument("--trajectory-samples", type=int, default=12)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--probe-epochs", type=int, default=200)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto|cpu|cuda",
    )
    parser.add_argument(
        "--hf-home",
        type=str,
        default="",
        help="Optional HF_HOME cache path.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Enable HuggingFace offline flags.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    arg = device_arg.strip().lower()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device=cuda requested but CUDA is not available")
    return torch.device(arg)


def load_samples(path: Path, max_samples: int = 0) -> List[TaskSample]:
    samples: List[TaskSample] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            uid = str(row.get("id", f"sample_{idx:04d}"))
            samples.append(
                TaskSample(
                    uid=uid,
                    text=text,
                    group_id=str(row.get("group_id", "unknown")),
                    object_label=str(row.get("object_label", "unknown")),
                    action_label=str(row.get("action_label", "unknown")),
                    prefix_char_end=(
                        int(row["prefix_char_end"]) if row.get("prefix_char_end") is not None else None
                    ),
                    diverge_char_start=(
                        int(row["diverge_char_start"]) if row.get("diverge_char_start") is not None else None
                    ),
                )
            )
            if max_samples > 0 and len(samples) >= max_samples:
                break
    if len(samples) < 2:
        raise ValueError("Need at least 2 valid samples for evaluation.")
    return samples


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


def extract_features(
    samples: Sequence[TaskSample],
    model_name: str,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> List[SampleFeatures]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    features: List[Optional[SampleFeatures]] = [None for _ in samples]
    special_ids = set(tokenizer.all_special_ids)

    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            end = min(len(samples), start + batch_size)
            batch = samples[start:end]
            texts = [x.text for x in batch]

            tokenized = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                return_offsets_mapping=True,
            )

            offsets = tokenized["offset_mapping"].clone()
            input_ids = tokenized["input_ids"].to(device)
            attention_mask = tokenized["attention_mask"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask)
            token_embeddings = out.last_hidden_state.detach().cpu()
            global_embeddings = masked_mean_pool(token_embeddings, tokenized["attention_mask"]).detach().cpu()

            for i, sample in enumerate(batch):
                ids_i = tokenized["input_ids"][i].tolist()
                mask_i = tokenized["attention_mask"][i].bool().tolist()
                offset_i = offsets[i].tolist()
                emb_i = token_embeddings[i]
                global_i = global_embeddings[i]

                keep_indices: List[int] = []
                for t, tok_id in enumerate(ids_i):
                    if not mask_i[t]:
                        continue
                    if tok_id in special_ids:
                        continue
                    keep_indices.append(t)

                if not keep_indices:
                    for t, flag in enumerate(mask_i):
                        if flag:
                            keep_indices.append(t)

                kept_emb = emb_i[keep_indices].contiguous()
                kept_ids = [ids_i[t] for t in keep_indices]
                kept_offsets = [tuple(offset_i[t]) for t in keep_indices]
                token_strings = tokenizer.convert_ids_to_tokens(kept_ids)

                features[start + i] = SampleFeatures(
                    token_embeddings=kept_emb,
                    token_strings=token_strings,
                    token_offsets=kept_offsets,
                    global_embedding=global_i,
                )

    return [x for x in features if x is not None]


def cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_n = F.normalize(a, dim=-1)
    b_n = F.normalize(b, dim=-1)
    return a_n @ b_n.transpose(0, 1)


def save_heatmap(
    matrix: torch.Tensor,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    title: str,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    m = matrix.detach().cpu().numpy()
    fig_w = max(6.0, min(14.0, 0.35 * len(x_labels)))
    fig_h = max(5.0, min(12.0, 0.35 * len(y_labels)))

    plt.figure(figsize=(fig_w, fig_h))
    plt.imshow(m, cmap="viridis", vmin=-1.0, vmax=1.0, aspect="auto")
    plt.colorbar()
    plt.title(title)

    x_step = max(1, len(x_labels) // 25)
    y_step = max(1, len(y_labels) // 25)

    x_ticks = list(range(0, len(x_labels), x_step))
    y_ticks = list(range(0, len(y_labels), y_step))

    plt.xticks(x_ticks, [x_labels[i] for i in x_ticks], rotation=90, fontsize=8)
    plt.yticks(y_ticks, [y_labels[i] for i in y_ticks], fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def select_heatmap_pairs(samples: Sequence[TaskSample], max_pairs: int) -> List[Tuple[int, int, str]]:
    buckets: Dict[str, List[Tuple[int, int, str]]] = {
        "same_action_diff_object": [],
        "same_object_diff_action": [],
        "diff_object_diff_action": [],
    }

    n = len(samples)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = samples[i], samples[j]
            if a.action_label == b.action_label and a.object_label != b.object_label:
                buckets["same_action_diff_object"].append((i, j, "same_action_diff_object"))
            elif a.object_label == b.object_label and a.action_label != b.action_label:
                buckets["same_object_diff_action"].append((i, j, "same_object_diff_action"))
            elif a.object_label != b.object_label and a.action_label != b.action_label:
                buckets["diff_object_diff_action"].append((i, j, "diff_object_diff_action"))

    for key in buckets:
        random.shuffle(buckets[key])

    picked: List[Tuple[int, int, str]] = []
    seen = set()
    ordered_keys = ["same_action_diff_object", "same_object_diff_action", "diff_object_diff_action"]

    while len(picked) < max_pairs:
        advanced = False
        for key in ordered_keys:
            if len(picked) >= max_pairs:
                break
            while buckets[key]:
                i, j, label = buckets[key].pop(0)
                k = (min(i, j), max(i, j))
                if k in seen:
                    continue
                seen.add(k)
                picked.append((i, j, label))
                advanced = True
                break
        if not advanced:
            break

    return picked[:max_pairs]


def gather_region_indices(offsets: Sequence[Tuple[int, int]], start: Optional[int], end: Optional[int]) -> List[int]:
    if start is None and end is None:
        return []
    picked: List[int] = []
    for idx, (tok_s, tok_e) in enumerate(offsets):
        if end is not None and tok_e <= end:
            picked.append(idx)
        elif start is not None and tok_s >= start:
            picked.append(idx)
    return picked


def pair_region_metrics(
    sample_a: TaskSample,
    feat_a: SampleFeatures,
    sample_b: TaskSample,
    feat_b: SampleFeatures,
    sim: torch.Tensor,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    prefix_a = gather_region_indices(feat_a.token_offsets, None, sample_a.prefix_char_end)
    prefix_b = gather_region_indices(feat_b.token_offsets, None, sample_b.prefix_char_end)
    div_a = gather_region_indices(feat_a.token_offsets, sample_a.diverge_char_start, None)
    div_b = gather_region_indices(feat_b.token_offsets, sample_b.diverge_char_start, None)

    if prefix_a and prefix_b:
        prefix_sim = sim[prefix_a][:, prefix_b].mean().item()
        metrics["prefix_mean_similarity"] = float(prefix_sim)
    if div_a and div_b:
        diverge_sim = sim[div_a][:, div_b].mean().item()
        metrics["diverge_mean_similarity"] = float(diverge_sim)
    if "prefix_mean_similarity" in metrics and "diverge_mean_similarity" in metrics:
        metrics["prefix_minus_diverge"] = (
            metrics["prefix_mean_similarity"] - metrics["diverge_mean_similarity"]
        )

    return metrics


def run_heatmap_eval(
    samples: Sequence[TaskSample],
    feats: Sequence[SampleFeatures],
    output_dir: Path,
    max_pairs: int,
) -> Dict[str, object]:
    out_dir = output_dir / "heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = select_heatmap_pairs(samples, max_pairs=max_pairs)
    records: List[Dict[str, object]] = []

    for idx, (i, j, pair_type) in enumerate(selected):
        a, b = samples[i], samples[j]
        fa, fb = feats[i], feats[j]

        sim = cosine_matrix(fa.token_embeddings, fb.token_embeddings)
        filename = f"pair_{idx:02d}_{pair_type}_{a.uid}_{b.uid}.png"
        save_heatmap(
            matrix=sim,
            x_labels=fb.token_strings,
            y_labels=fa.token_strings,
            title=f"{pair_type}: {a.uid} vs {b.uid}",
            output_path=out_dir / filename,
        )

        rec: Dict[str, object] = {
            "pair_type": pair_type,
            "sample_a": a.uid,
            "sample_b": b.uid,
            "image": str((out_dir / filename).as_posix()),
            "mean_similarity": float(sim.mean().item()),
            "max_similarity": float(sim.max().item()),
        }
        rec.update(pair_region_metrics(a, fa, b, fb, sim))
        records.append(rec)

    return {
        "num_pairs": len(records),
        "pairs": records,
    }


def pca_project(x: torch.Tensor, out_dim: int = 2) -> torch.Tensor:
    x = x.float()
    x = x - x.mean(dim=0, keepdim=True)
    q = min(out_dim, x.shape[1], x.shape[0] - 1)
    if q <= 0:
        return torch.zeros((x.shape[0], out_dim), dtype=torch.float32)
    _, _, v = torch.pca_lowrank(x, q=q)
    proj = x @ v[:, :q]
    if q < out_dim:
        pad = torch.zeros((x.shape[0], out_dim - q), dtype=proj.dtype)
        proj = torch.cat([proj, pad], dim=1)
    return proj


def choose_trajectory_indices(samples: Sequence[TaskSample], max_count: int) -> List[int]:
    by_group: Dict[str, List[int]] = {}
    for idx, s in enumerate(samples):
        by_group.setdefault(s.group_id, []).append(idx)

    picked: List[int] = []
    while len(picked) < max_count:
        changed = False
        for _, ids in by_group.items():
            if not ids:
                continue
            picked.append(ids.pop(0))
            changed = True
            if len(picked) >= max_count:
                break
        if not changed:
            break
    return picked


def run_trajectory_eval(
    samples: Sequence[TaskSample],
    feats: Sequence[SampleFeatures],
    output_dir: Path,
    trajectory_samples: int,
) -> Dict[str, object]:
    import matplotlib.pyplot as plt

    out_dir = output_dir / "trajectories"
    out_dir.mkdir(parents=True, exist_ok=True)

    picked = choose_trajectory_indices(samples, max_count=trajectory_samples)
    if not picked:
        return {"num_sequences": 0, "image": ""}

    chunks: List[torch.Tensor] = []
    lengths: List[int] = []
    for idx in picked:
        emb = feats[idx].token_embeddings
        chunks.append(emb)
        lengths.append(emb.shape[0])

    all_tokens = torch.cat(chunks, dim=0)
    projected = pca_project(all_tokens, out_dim=2)

    group_names = sorted({samples[i].group_id for i in picked})
    group_to_color = {g: c for g, c in zip(group_names, plt.cm.tab10.colors)}

    fig = plt.figure(figsize=(12, 8))
    cursor = 0
    for idx, tok_len in zip(picked, lengths):
        coords = projected[cursor : cursor + tok_len]
        cursor += tok_len

        sample = samples[idx]
        color = group_to_color.get(sample.group_id, (0.5, 0.5, 0.5))
        xs = coords[:, 0].numpy()
        ys = coords[:, 1].numpy()

        plt.plot(xs, ys, marker="o", markersize=2.5, linewidth=1.0, color=color, alpha=0.8)
        plt.text(xs[0], ys[0], f"{sample.uid}:start", fontsize=7, color=color)
        plt.text(xs[-1], ys[-1], f"{sample.uid}:end", fontsize=7, color=color)

    handles = []
    labels = []
    for g, c in group_to_color.items():
        handles.append(plt.Line2D([0], [0], color=c, lw=2))
        labels.append(g)

    plt.legend(handles, labels, fontsize=8)
    plt.title("Token Trajectory (PCA) on Frozen Language Encoder")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()

    out_path = out_dir / "token_trajectory_pca.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)

    return {
        "num_sequences": len(picked),
        "sample_ids": [samples[i].uid for i in picked],
        "image": str(out_path.as_posix()),
    }


def topk_retrieval(sim: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    n = sim.shape[0]
    hits = 0
    for i in range(n):
        scores = sim[i].clone()
        scores[i] = -1e9
        kk = min(k, n - 1)
        if kk <= 0:
            continue
        top_idx = torch.topk(scores, k=kk).indices
        if (labels[top_idx] == labels[i]).any().item():
            hits += 1
    return hits / max(n, 1)


def run_soft_target_eval(
    samples: Sequence[TaskSample],
    feats: Sequence[SampleFeatures],
    output_dir: Path,
    temperature: float,
) -> Dict[str, object]:
    out_dir = output_dir / "soft_target"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_text = [s.group_id for s in samples]
    label_map: Dict[str, int] = {}
    labels = []
    for x in labels_text:
        if x not in label_map:
            label_map[x] = len(label_map)
        labels.append(label_map[x])
    labels_t = torch.tensor(labels, dtype=torch.long)

    global_emb = torch.stack([f.global_embedding for f in feats], dim=0)
    global_emb = F.normalize(global_emb, dim=-1)

    sim = global_emb @ global_emb.transpose(0, 1)
    soft = F.softmax(sim / max(temperature, 1e-6), dim=-1)

    intra_sim: List[float] = []
    inter_sim: List[float] = []
    intra_soft: List[float] = []
    inter_soft: List[float] = []

    n = sim.shape[0]
    for i in range(n):
        same = labels_t == labels_t[i]
        same[i] = False
        diff = labels_t != labels_t[i]

        if same.any():
            intra_sim.append(float(sim[i][same].mean().item()))
            intra_soft.append(float(soft[i][same].mean().item()))
        if diff.any():
            inter_sim.append(float(sim[i][diff].mean().item()))
            inter_soft.append(float(soft[i][diff].mean().item()))

    entropy = -(soft * soft.clamp(min=1e-9).log()).sum(dim=-1)

    top1 = topk_retrieval(sim, labels_t, k=1)
    top5 = topk_retrieval(sim, labels_t, k=5)

    torch.save(sim, out_dir / "global_similarity.pt")
    torch.save(soft, out_dir / "soft_target.pt")

    save_heatmap(
        matrix=sim,
        x_labels=[s.uid for s in samples],
        y_labels=[s.uid for s in samples],
        title="Global Similarity Matrix",
        output_path=out_dir / "global_similarity.png",
    )
    save_heatmap(
        matrix=soft,
        x_labels=[s.uid for s in samples],
        y_labels=[s.uid for s in samples],
        title="Soft Target Matrix",
        output_path=out_dir / "soft_target.png",
    )

    mean_intra_sim = float(sum(intra_sim) / max(len(intra_sim), 1))
    mean_inter_sim = float(sum(inter_sim) / max(len(inter_sim), 1))
    mean_intra_soft = float(sum(intra_soft) / max(len(intra_soft), 1))
    mean_inter_soft = float(sum(inter_soft) / max(len(inter_soft), 1))

    return {
        "num_groups": len(label_map),
        "temperature": float(temperature),
        "mean_intra_similarity": mean_intra_sim,
        "mean_inter_similarity": mean_inter_sim,
        "similarity_margin": mean_intra_sim - mean_inter_sim,
        "mean_intra_soft_target": mean_intra_soft,
        "mean_inter_soft_target": mean_inter_soft,
        "soft_target_margin": mean_intra_soft - mean_inter_soft,
        "soft_target_entropy_mean": float(entropy.mean().item()),
        "soft_target_entropy_std": float(entropy.std(unbiased=False).item()),
        "top1_retrieval": float(top1),
        "top5_retrieval": float(top5),
        "similarity_image": str((out_dir / "global_similarity.png").as_posix()),
        "soft_target_image": str((out_dir / "soft_target.png").as_posix()),
    }


def macro_f1(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    f1s: List[float] = []
    for c in range(num_classes):
        support = (target == c).sum().item()
        if support == 0:
            continue
        tp = ((pred == c) & (target == c)).sum().item()
        fp = ((pred == c) & (target != c)).sum().item()
        fn = ((pred != c) & (target == c)).sum().item()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if precision + recall == 0:
            f1s.append(0.0)
        else:
            f1s.append(2.0 * precision * recall / (precision + recall))
    return float(sum(f1s) / max(len(f1s), 1))


def linear_probe_tokens(
    token_features: List[torch.Tensor],
    sentence_labels: Sequence[str],
    seed: int,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Dict[str, float]:
    label_set = sorted(set(sentence_labels))
    if len(label_set) < 2:
        return {"enabled": 0.0}

    label_to_idx = {x: i for i, x in enumerate(label_set)}
    sent_y = [label_to_idx[x] for x in sentence_labels]

    by_class: Dict[int, List[int]] = {}
    for idx, y in enumerate(sent_y):
        by_class.setdefault(y, []).append(idx)

    rnd = random.Random(seed)
    train_sent: set[int] = set()
    test_sent: set[int] = set()

    for _, idxs in by_class.items():
        rnd.shuffle(idxs)
        if len(idxs) == 1:
            train_sent.add(idxs[0])
            continue
        test_count = max(1, int(round(0.2 * len(idxs))))
        test_count = min(test_count, len(idxs) - 1)
        test_ids = idxs[:test_count]
        train_ids = idxs[test_count:]
        test_sent.update(test_ids)
        train_sent.update(train_ids)

    if not test_sent:
        all_idx = list(range(len(token_features)))
        rnd.shuffle(all_idx)
        test_sent.add(all_idx[0])
        train_sent = set(all_idx[1:])

    x_train_parts: List[torch.Tensor] = []
    y_train_parts: List[torch.Tensor] = []
    x_test_parts: List[torch.Tensor] = []
    y_test_parts: List[torch.Tensor] = []

    for idx, tok in enumerate(token_features):
        y = sent_y[idx]
        y_t = torch.full((tok.shape[0],), y, dtype=torch.long)
        if idx in train_sent:
            x_train_parts.append(tok)
            y_train_parts.append(y_t)
        else:
            x_test_parts.append(tok)
            y_test_parts.append(y_t)

    if not x_train_parts or not x_test_parts:
        return {"enabled": 0.0}

    x_train = torch.cat(x_train_parts, dim=0).float()
    y_train = torch.cat(y_train_parts, dim=0)
    x_test = torch.cat(x_test_parts, dim=0).float()
    y_test = torch.cat(y_test_parts, dim=0)

    model = nn.Linear(x_train.shape[1], len(label_set))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    bs = min(1024, x_train.shape[0])
    for _ in range(max(1, epochs)):
        perm = torch.randperm(x_train.shape[0])
        for st in range(0, x_train.shape[0], bs):
            idx = perm[st : st + bs]
            logits = model(x_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        pred = model(x_test).argmax(dim=-1)

    acc = float((pred == y_test).float().mean().item())
    f1 = macro_f1(pred, y_test, len(label_set))

    return {
        "enabled": 1.0,
        "num_classes": float(len(label_set)),
        "num_train_tokens": float(x_train.shape[0]),
        "num_test_tokens": float(x_test.shape[0]),
        "accuracy": acc,
        "macro_f1": f1,
    }


def run_token_probe_eval(
    samples: Sequence[TaskSample],
    feats: Sequence[SampleFeatures],
    output_dir: Path,
    seed: int,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Dict[str, object]:
    out_dir = output_dir / "token_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    token_feats = [f.token_embeddings for f in feats]

    object_metrics = linear_probe_tokens(
        token_features=token_feats,
        sentence_labels=[s.object_label for s in samples],
        seed=seed,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
    )
    action_metrics = linear_probe_tokens(
        token_features=token_feats,
        sentence_labels=[s.action_label for s in samples],
        seed=seed,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
    )

    summary = {
        "object_probe": object_metrics,
        "action_probe": action_metrics,
    }

    with (out_dir / "token_probe_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def write_report(report: Dict[str, object], output_dir: Path) -> None:
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines: List[str] = []
    lines.append("# Language Encoder Evaluation Report")
    lines.append("")
    lines.append(f"- Model: {report['model_name']}")
    lines.append(f"- Num samples: {report['num_samples']}")
    lines.append(f"- Data file: {report['data_file']}")
    lines.append("")

    soft = report["soft_target"]
    lines.append("## Soft Target Quality")
    lines.append(f"- similarity_margin: {soft['similarity_margin']:.4f}")
    lines.append(f"- soft_target_margin: {soft['soft_target_margin']:.4f}")
    lines.append(f"- top1_retrieval: {soft['top1_retrieval']:.4f}")
    lines.append(f"- top5_retrieval: {soft['top5_retrieval']:.4f}")
    lines.append(f"- entropy_mean: {soft['soft_target_entropy_mean']:.4f}")
    lines.append("")

    hm = report["heatmap"]
    lines.append("## Token Similarity Heatmaps")
    lines.append(f"- num_pairs: {hm['num_pairs']}")
    for rec in hm["pairs"]:
        lines.append(
            f"- {rec['pair_type']} ({rec['sample_a']} vs {rec['sample_b']}): mean={rec['mean_similarity']:.4f}"
        )
    lines.append("")

    traj = report["trajectory"]
    lines.append("## Trajectory Visualization")
    lines.append(f"- num_sequences: {traj['num_sequences']}")
    lines.append(f"- image: {traj['image']}")
    lines.append("")

    probe = report["token_probe"]
    lines.append("## Token Discrimination (Linear Probe)")
    lines.append(f"- object_probe: {json.dumps(probe['object_probe'])}")
    lines.append(f"- action_probe: {json.dumps(probe['action_probe'])}")
    lines.append("")

    with (output_dir / "report.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    device = resolve_device(args.device)

    data_path = Path(args.data_file)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(data_path, max_samples=args.max_samples)
    feats = extract_features(
        samples=samples,
        model_name=args.model_name,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )

    heatmap_metrics = run_heatmap_eval(
        samples=samples,
        feats=feats,
        output_dir=out_dir,
        max_pairs=args.num_heatmap_pairs,
    )
    trajectory_metrics = run_trajectory_eval(
        samples=samples,
        feats=feats,
        output_dir=out_dir,
        trajectory_samples=args.trajectory_samples,
    )
    soft_target_metrics = run_soft_target_eval(
        samples=samples,
        feats=feats,
        output_dir=out_dir,
        temperature=args.soft_label_temperature,
    )
    probe_metrics = run_token_probe_eval(
        samples=samples,
        feats=feats,
        output_dir=out_dir,
        seed=args.seed,
        epochs=args.probe_epochs,
        lr=args.probe_lr,
        weight_decay=args.probe_weight_decay,
    )

    report: Dict[str, object] = {
        "model_name": args.model_name,
        "data_file": str(data_path.as_posix()),
        "num_samples": len(samples),
        "device": str(device),
        "heatmap": heatmap_metrics,
        "trajectory": trajectory_metrics,
        "soft_target": soft_target_metrics,
        "token_probe": probe_metrics,
    }
    write_report(report, out_dir)

    print("[language-encoder-eval] finished")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
