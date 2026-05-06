import atexit
import gc
import os
import signal
import sys
import time
from datetime import datetime
from functools import partial
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import lightning
import torch
torch.set_float32_matmul_precision('medium')
import torch.distributed as tdist
import wandb
from lightning.fabric import Fabric
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from SDAT.trainer import VQVAETrainer
from SDAT.model import build_vqvae_model
from SDAT.utils.normalizer import build_normalizer_from_stats
from SDAT.optim.amp_opt import AmpOptimizer
from SDAT.optim.lr_control import filter_params, lr_wd_annealing
from SDAT.utils import misc


def _load_augment_table(cfg) -> Optional[dict]:
    """Load the verb-swap augment_table.json if configured.

    Config key: ``augment_table_path`` (str, optional).
    Returns None when not configured or file is missing.
    """
    path = cfg.get("augment_table_path", None)
    if not path:
        return None
    import json as _json
    import os as _os
    if not _os.path.isfile(path):
        print(f"[SDAT] WARNING: augment_table_path={path!r} not found – skipping verb-swap augmentation")
        return None
    with open(path, encoding="utf-8") as f:
        table = _json.load(f)
    print(f"[SDAT] loaded augment_table with {len(table)} entries from {path}")
    return table


def _resolve_align_flags(cfg: DictConfig) -> Tuple[bool, bool, bool]:
    """Derive (align_enable, align_episode_level, dual_stream_enable) from train_strategy.

    For align_only / two_stage_align_recon, all three are forced True.
    For recon_only, all three are False (alignment is skipped at runtime).
    For standard, fall back to explicit cfg values (backward compatible).
    """
    strategy = str(cfg.get("train_strategy", "standard")).lower().strip()
    if strategy in ("align_only", "two_stage", "two_stage_align_recon", "align_then_recon"):
        return True, True, True
    if strategy == "recon_only":
        return False, False, False
    # standard: respect user-specified flags
    return (
        bool(cfg.get("align_enable", False)),
        bool(cfg.get("align_episode_level", False)),
        bool(cfg.get("dual_stream_enable", False)),
    )


def build_runtime_vqvae_config(cfg: DictConfig) -> DictConfig:
    """Convert flat lerobot training cfg to runtime cfg consumed by policy."""
    resolved_align_enable, _, _ = _resolve_align_flags(cfg)
    runtime_cfg = {
        "horizon": int(cfg.get("horizon", 16)),
        "patch_size": int(cfg.get("patch_size", 1)),
        "model_cfg": {
            "codebook_size": int(cfg.get("codebook_size", 512)),
            "codebook_dim": int(cfg.get("codebook_dim", 32)),
            "ch": int(cfg.get("ch", 48)),
            "ch_mult": list(cfg.get("ch_mult", [2, 4, 8])),
            "action_dim": int(cfg.get("action_dim", 7)),
            "dropout": float(cfg.get("dropout", 0.1)),
            "patchwise": cfg.get("patchwise", None),
            "align_enable": resolved_align_enable,
            "align_model_name": str(cfg.get("align_model_name", "BAAI/bge-large-en-v1.5")),
            "align_proj_dim": int(cfg.get("align_proj_dim", 256)),
            "align_warmup_steps": int(cfg.get("align_warmup_steps", 1000)),
            "align_max_length": int(cfg.get("align_max_length", 64)),
            "align_objective": str(cfg.get("align_objective", "seq_soft_nce")),
            "align_seq_weight": float(cfg.get("align_seq_weight", 0.1)),
            "align_seq_temperature": float(cfg.get("align_seq_temperature", 0.07)),
            "align_soft_label_temperature": float(cfg.get("align_soft_label_temperature", 0.07)),
            "align_seq_pooling_mode": str(cfg.get("align_seq_pooling_mode", "token_max")),
            "align_action_pooling_mode": str(cfg.get("align_action_pooling_mode", "token_lse")),
            "align_action_lse_temperature": float(cfg.get("align_action_lse_temperature", 0.5)),
            "align_soft_label_mix": float(cfg.get("align_soft_label_mix", 1.0)),
            "align_verb_file": str(cfg.get("align_verb_file", "")),
            "align_verb_prior_weight": float(cfg.get("align_verb_prior_weight", 0.0)),
            "align_verb_prior_temperature": float(cfg.get("align_verb_prior_temperature", 0.1)),
            "align_text_adapter_enable": bool(cfg.get("align_text_adapter_enable", False)),
            "align_text_adapter_bottleneck_dim": int(cfg.get("align_text_adapter_bottleneck_dim", 128)),
        },
        "quant_cfg": {
            "beta": float(cfg.get("beta", 0.25)),
            "znorm": bool(cfg.get("znorm", True)),
            "quant_conv_ks": int(cfg.get("quant_conv_ks", 3)),
            "quant_resi": float(cfg.get("quant_resi", 0.5)),
            "share_quant_resi": int(cfg.get("share_quant_resi", 0)),
            "patch_nums": list(cfg.get("patch_nums", [1, 2, 4])),
            "vae_init": float(cfg.get("vae_init", -0.1)),
            "vocab_init": float(cfg.get("vocab_init", -1.0)),
            "codebook_reset": cfg.get("codebook_reset", None),
        },
    }
    return OmegaConf.create(runtime_cfg)


def is_runtime_vqvae_config(cfg: DictConfig) -> bool:
    return bool("model_cfg" in cfg and "quant_cfg" in cfg)


def save_vqvae_configs(work_dir: str, train_cfg: DictConfig) -> None:
    """Save both training cfg and runtime cfg automatically.

    - train_config.yaml: full training config for reproduction
    - config.yaml: runtime config for policy-side VQVAE loading
    """
    os.makedirs(work_dir, exist_ok=True)
    OmegaConf.save(config=train_cfg, f=os.path.join(work_dir, "train_config.yaml"))

    runtime_cfg = train_cfg if is_runtime_vqvae_config(train_cfg) else build_runtime_vqvae_config(train_cfg)
    OmegaConf.save(config=runtime_cfg, f=os.path.join(work_dir, "config.yaml"))


def build_experiment_suffix(cfg: DictConfig) -> str:
    return "_".join(
        [
            f"h_{int(cfg.get('horizon', 16))}",
            f"bs_{int(cfg.get('batch_size', 256))}",
            f"cbs_{int(cfg.get('codebook_size', 512))}",
            f"cbd_{int(cfg.get('codebook_dim', 32))}",
            f"ch_{int(cfg.get('ch', 48))}",
        ]
    )


def _phase_subdir(train_strategy: str) -> str:
    """Map train_strategy to a human-readable phase folder name.

    two_stage* starts in the align phase; the recon sub-dir is derived later.
    """
    s = str(train_strategy).lower().strip()
    if s == "align_only":
        return "align"
    if s == "recon_only":
        return "recon"
    if s in {"two_stage", "two_stage_align_recon", "align_then_recon"}:
        return "align"  # initial phase; recon dir is derived in run_vqvae_training
    return "standard"


def resolve_shared_work_dir(fabric: Fabric, cfg: DictConfig) -> str:
    """Build output directory: outputs/sdat/<phase>/<name>/<date>.

    ``output_name`` (cfg key): user-supplied run name, e.g. ``verb_adapter_run1``.
    If empty/unset, only the timestamp is used as the leaf directory.
    """
    work_dir = ""
    if fabric.is_global_zero:
        current_date = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        phase = _phase_subdir(str(cfg.get("train_strategy", "standard")))
        output_name = str(cfg.get("output_name", "")).strip()
        if output_name:
            work_dir = os.path.join("outputs/sdat", phase, output_name, current_date)
        else:
            work_dir = os.path.join("outputs/sdat", phase, current_date)
        os.makedirs(work_dir, exist_ok=True)

    if tdist.is_available() and tdist.is_initialized():
        payload = [work_dir]
        tdist.broadcast_object_list(payload, src=0)
        work_dir = str(payload[0])

    os.makedirs(work_dir, exist_ok=True)
    return work_dir


def _build_lerobot_dataset_kwargs(cfg: DictConfig) -> Dict[str, str]:
    repo_id = cfg.get("repo_id", None)
    if repo_id is None or str(repo_id).strip() in {"", "???"}:
        raise ValueError("cfg.repo_id must be set for LeRobot dataset training.")

    kwargs: Dict[str, str] = {"repo_id": str(repo_id)}
    root = cfg.get("root", None)
    revision = cfg.get("revision", None)

    if root is not None and str(root).strip() not in {"", "???"}:
        kwargs["root"] = str(root)
    if revision is not None and str(revision).strip() not in {"", "???"}:
        kwargs["revision"] = str(revision)
    return kwargs


def build_action_preprocess_fn(dataset: LeRobotDataset, cfg: DictConfig, horizon: Optional[int]) -> Callable:
    mode = str(cfg.get("action_norm_mode", "quantile")).lower().strip()

    normalizer = None
    if mode != "none":
        stats = getattr(getattr(dataset, "meta", None), "stats", None)
        action_stats = stats.get("action", None) if isinstance(stats, dict) else None
        if not isinstance(action_stats, dict):
            action_stats = stats.get("actions", None) if isinstance(stats, dict) else None

        if isinstance(action_stats, dict):
            if "count" in action_stats:
                count_v = torch.as_tensor(action_stats["count"]).reshape(-1)[0].item()
            else:
                count_v = len(dataset)
            norm_stats = {
                "action_dim": int(torch.as_tensor(action_stats["mean" if "mean" in action_stats else "min"]).numel()),
                "count": int(count_v),
                "mean": torch.as_tensor(action_stats.get("mean"), dtype=torch.float32).view(-1)
                if action_stats.get("mean") is not None
                else None,
                "std": torch.as_tensor(action_stats.get("std"), dtype=torch.float32).view(-1)
                if action_stats.get("std") is not None
                else None,
                "min": torch.as_tensor(action_stats.get("min"), dtype=torch.float32).view(-1)
                if action_stats.get("min") is not None
                else None,
                "max": torch.as_tensor(action_stats.get("max"), dtype=torch.float32).view(-1)
                if action_stats.get("max") is not None
                else None,
                "q01": torch.as_tensor(action_stats.get("q01"), dtype=torch.float32).view(-1)
                if action_stats.get("q01") is not None
                else None,
                "q99": torch.as_tensor(action_stats.get("q99"), dtype=torch.float32).view(-1)
                if action_stats.get("q99") is not None
                else None,
            }
            try:
                normalizer = build_normalizer_from_stats(mode, norm_stats)
            except Exception:
                normalizer = None

    if normalizer is None and mode != "none":
        print(f"[warn] cannot build normalizer from dataset.meta.stats, fallback to no normalization (mode={mode})")

    def preprocess(batch: Dict, device: torch.device) -> torch.Tensor:
        if "action" in batch:
            action_seq = batch["action"]
        elif "actions" in batch:
            action_seq = batch["actions"]
        else:
            raise KeyError("Batch must contain 'action' or 'actions'.")

        action_seq = torch.as_tensor(action_seq, dtype=torch.float32, device=device)
        if action_seq.ndim == 2:
            action_seq = action_seq.unsqueeze(1)

        if horizon is not None:
            valid_len = int(action_seq.shape[1])
            if valid_len > horizon:
                action_seq = action_seq[:, :horizon]
            elif valid_len < horizon:
                pad_len = horizon - valid_len
                pad_tensor = action_seq[:, -1:, :].repeat(1, pad_len, 1)
                action_seq = torch.cat([action_seq, pad_tensor], dim=1)

        if normalizer is not None:
            action_seq = normalizer.normalize(action_seq)
        return action_seq

    return preprocess


def build_vqvae_model_from_config(device: torch.device, cfg: DictConfig):
    runtime_cfg = build_runtime_vqvae_config(cfg)
    vae_wo_ddp = build_vqvae_model(
        device=device,
        **runtime_cfg.model_cfg,
        **runtime_cfg.quant_cfg,
    )
    return vae_wo_ddp


def _parse_text_keys(cfg: DictConfig) -> List[str]:
    raw = cfg.get("align_text_keys", ["instruction", "language", "text", "task_description", "task"])
    if isinstance(raw, str):
        vals = [x.strip() for x in raw.split(",") if x.strip()]
        return vals if vals else ["instruction", "language", "text", "task_description", "task"]
    if isinstance(raw, Sequence):
        vals = [str(x).strip() for x in raw if str(x).strip()]
        return vals if vals else ["instruction", "language", "text", "task_description", "task"]
    return ["instruction", "language", "text", "task_description", "task"]


def _parse_action_mask_keys(cfg: DictConfig) -> List[str]:
    raw = cfg.get("align_action_mask_keys", ["action_mask", "action_pad_mask", "action_is_pad"])
    if isinstance(raw, str):
        vals = [x.strip() for x in raw.split(",") if x.strip()]
        return vals if vals else ["action_mask", "action_pad_mask", "action_is_pad"]
    if isinstance(raw, Sequence):
        vals = [str(x).strip() for x in raw if str(x).strip()]
        return vals if vals else ["action_mask", "action_pad_mask", "action_is_pad"]
    return ["action_mask", "action_pad_mask", "action_is_pad"]


def _extract_texts_from_batch(batch: Dict, text_keys: List[str], batch_size: int) -> Optional[List[str]]:
    for key in text_keys:
        if key not in batch:
            continue
        value = batch[key]

        if isinstance(value, (list, tuple)):
            texts = [str(x) for x in value]
            if len(texts) == batch_size:
                return texts

        if isinstance(value, str):
            return [value for _ in range(batch_size)]

        if hasattr(value, "tolist"):
            maybe_list = value.tolist()
            if isinstance(maybe_list, list):
                texts = [str(x) for x in maybe_list]
                if len(texts) == batch_size:
                    return texts

    return None


def _extract_action_mask_from_batch(
    batch: Dict,
    mask_keys: List[str],
    batch_size: int,
    horizon: int,
    device: torch.device,
) -> torch.Tensor:
    for key in mask_keys:
        if key not in batch:
            continue
        value = batch[key]

        if not torch.is_tensor(value):
            try:
                value = torch.as_tensor(value)
            except Exception:
                continue

        m = value.to(device)
        if m.ndim == 1:
            if m.shape[0] != batch_size:
                continue
            m = m.unsqueeze(1)
        if m.ndim >= 3:
            m = m.reshape(m.shape[0], m.shape[1], -1)[..., 0]
        if m.ndim != 2 or m.shape[0] != batch_size:
            continue

        m = (m > 0)
        if "is_pad" in key.lower() or "pad_mask" in key.lower():
            m = ~m

        if m.shape[1] > horizon:
            m = m[:, :horizon]
        elif m.shape[1] < horizon:
            pad = torch.zeros((batch_size, horizon - m.shape[1]), dtype=torch.bool, device=device)
            m = torch.cat([m, pad], dim=1)

        return m

    return torch.ones((batch_size, horizon), dtype=torch.bool, device=device)


class LeRobotEpisodeDataset(Dataset):
    def __init__(
        self,
        dataset: LeRobotDataset,
        temporal_stride: int = 1,
        min_episode_len: int = 16,
        max_episode_len: int = 0,
    ):
        self.dataset = dataset
        self.temporal_stride = max(1, int(temporal_stride))
        self.min_episode_len = max(1, int(min_episode_len))
        self.max_episode_len = max(0, int(max_episode_len))
        self.action_table = self.dataset.hf_dataset.select_columns(["action"])

        self.episodes: List[Dict[str, object]] = []
        meta_episodes = getattr(getattr(self.dataset, "meta", None), "episodes", None)
        if meta_episodes is None:
            raise RuntimeError("LeRobotDataset.meta.episodes is required for episode-level alignment.")

        for ep in meta_episodes:
            start = int(ep.get("dataset_from_index", -1))
            end = int(ep.get("dataset_to_index", -1))
            if start < 0 or end <= start:
                continue

            raw_len = end - start
            stride_len = (raw_len + self.temporal_stride - 1) // self.temporal_stride
            if self.max_episode_len > 0:
                stride_len = min(stride_len, self.max_episode_len)
            if stride_len < self.min_episode_len:
                continue

            tasks = ep.get("tasks", [])
            task_text = str(tasks[0]) if isinstance(tasks, (list, tuple)) and len(tasks) > 0 else ""
            self.episodes.append(
                {
                    "start": start,
                    "end": end,
                    "task_text": task_text,
                }
            )

        if len(self.episodes) == 0:
            raise RuntimeError("No valid episodes found. Check temporal_stride/min_episode_len/max_episode_len.")

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        ep = self.episodes[idx]
        start = int(ep["start"])
        end = int(ep["end"])

        action_list = self.action_table[start:end]["action"]
        if torch.is_tensor(action_list):
            actions = action_list.to(torch.float32)
        else:
            seq = [torch.as_tensor(a, dtype=torch.float32).reshape(-1) for a in action_list]
            if len(seq) == 0:
                raise RuntimeError(f"Episode slice is empty: start={start}, end={end}")
            actions = torch.stack(seq, dim=0)
        actions = actions[:: self.temporal_stride]

        if self.max_episode_len > 0 and actions.shape[0] > self.max_episode_len:
            begin = int(torch.randint(0, actions.shape[0] - self.max_episode_len + 1, ()).item())
            actions = actions[begin : begin + self.max_episode_len]

        if actions.shape[0] < self.min_episode_len:
            # Fallback to avoid random crop creating too-short sample on edge cases.
            take = min(actions.shape[0], self.min_episode_len)
            action_dim = int(actions.shape[1]) if actions.ndim == 2 else 7
            pad = actions[-1:, :].repeat(self.min_episode_len - take, 1) if take > 0 else torch.zeros((self.min_episode_len, action_dim))
            actions = torch.cat([actions[:take], pad], dim=0)

        return {
            "actions": actions,
            "task_text": str(ep["task_text"]),
        }


def collate_episode_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    bsz = len(batch)
    max_len = max(int(item["actions"].shape[0]) for item in batch)
    action_dim = int(batch[0]["actions"].shape[1])

    actions = torch.zeros((bsz, max_len, action_dim), dtype=torch.float32)
    action_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    task_text: List[str] = []

    for i, item in enumerate(batch):
        act = torch.as_tensor(item["actions"], dtype=torch.float32)
        t = int(act.shape[0])
        actions[i, :t] = act
        action_mask[i, :t] = True
        task_text.append(str(item["task_text"]))

    return {
        "actions": actions,
        "action_mask": action_mask,
        "task_text": task_text,
    }


def build_episode_chunks(
    actions: torch.Tensor,
    action_mask: torch.Tensor,
    chunk_size: int,
    stride: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    chunks: List[torch.Tensor] = []
    owners: List[int] = []
    bsz = int(actions.shape[0])

    for b in range(bsz):
        valid_len = int(action_mask[b].sum().item())
        if valid_len < chunk_size:
            continue

        starts = list(range(0, valid_len - chunk_size + 1, stride))
        last = valid_len - chunk_size
        if len(starts) == 0 or starts[-1] != last:
            starts.append(last)

        for s in starts:
            chunks.append(actions[b, s : s + chunk_size])
            owners.append(b)

    if len(chunks) == 0:
        raise RuntimeError("No valid chunks generated from episode batch. Check chunk size/stride and mask quality.")

    return torch.stack(chunks, dim=0), torch.tensor(owners, dtype=torch.long, device=actions.device)


def _compute_align_inject_scale(ep: int, cfg: DictConfig) -> float:
    start_ep = int(cfg.get("align_start_epoch", 0))
    ramp_eps = int(cfg.get("align_ramp_epochs", 0))

    if ep < start_ep:
        return 0.0
    if ramp_eps <= 0:
        return 1.0

    ratio = float(ep - start_ep + 1) / float(ramp_eps)
    return max(0.0, min(1.0, ratio))


def _set_module_requires_grad(module: Optional[torch.nn.Module], flag: bool) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = bool(flag)


def _configure_two_stage_phase_modules(trainer: VQVAETrainer, phase: str, freeze_codebook_decoder: bool) -> None:
    vae = trainer.vae_wo_ddp

    # Default: unfreeze trainable modules; text encoder stays frozen by design.
    for p in vae.parameters():
        p.requires_grad = True

    text_encoder = getattr(vae, "text_encoder", None)
    if isinstance(text_encoder, torch.nn.Module):
        for p in text_encoder.parameters():
            p.requires_grad = False

    if phase != "semantic_align" or not freeze_codebook_decoder:
        return

    # Stage-1 semantic phase: freeze codebook/decoder path.
    _set_module_requires_grad(getattr(vae, "quantizer", None), False)
    _set_module_requires_grad(getattr(vae, "decoder", None), False)
    _set_module_requires_grad(getattr(vae, "post_quant_conv", None), False)
    _set_module_requires_grad(getattr(vae, "patchwise_proj", None), False)

    # Keep encoder-side and alignment heads trainable.
    _set_module_requires_grad(getattr(vae, "encoder", None), True)
    _set_module_requires_grad(getattr(vae, "quant_conv", None), True)
    _set_module_requires_grad(getattr(vae, "patchwise_embed", None), True)
    _set_module_requires_grad(getattr(vae, "align_action_proj", None), True)
    _set_module_requires_grad(getattr(vae, "align_text_proj", None), True)
    _set_module_requires_grad(getattr(vae, "align_text_adapter", None), True)


def _count_trainable_params(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def build_lerobot_base_dataset(cfg: DictConfig) -> LeRobotDataset:
    kwargs = _build_lerobot_dataset_kwargs(cfg)

    horizon = int(cfg.get("horizon", 16))
    fps = cfg.get("fps", None)
    if fps is None:
        fps_probe = LeRobotDataset(**kwargs)
        fps = float(getattr(fps_probe, "fps", fps_probe.meta.fps))

    kwargs["delta_timestamps"] = {
        "action": [t / float(fps) for t in range(horizon)],
    }

    dataset = LeRobotDataset(**kwargs)

    align_enable = bool(cfg.get("align_enable", False))
    text_keys = _parse_text_keys(cfg)
    mask_keys = _parse_action_mask_keys(cfg)

    if hasattr(dataset, "select_columns"):
        wanted = ["action"]
        if align_enable:
            wanted.extend(text_keys)
            wanted.extend(mask_keys)

        available_cols = None
        if hasattr(dataset, "column_names"):
            available_cols = list(dataset.column_names)
        elif hasattr(dataset, "features") and dataset.features is not None:
            try:
                available_cols = list(dataset.features.keys())
            except Exception:
                available_cols = None

        kept = wanted
        if available_cols is not None:
            kept = [c for c in wanted if c in available_cols]
            if "action" not in kept and "action" in wanted:
                raise RuntimeError(f"Dataset is missing required action column. Available columns: {available_cols}")

        selected = dataset.select_columns(kept)
        if selected is not None:
            dataset = selected

        if align_enable and len([k for k in kept if k != "action"]) == 0:
            print(f"[warn] align_enable=True but no text columns were selected from dataset. tried={text_keys}")

    return dataset


def build_lerobot_episode_dataset(cfg: DictConfig) -> LeRobotEpisodeDataset:
    kwargs = _build_lerobot_dataset_kwargs(cfg)
    source_dataset = LeRobotDataset(**kwargs)
    return LeRobotEpisodeDataset(
        dataset=source_dataset,
        temporal_stride=int(cfg.get("episode_temporal_stride", 1)),
        min_episode_len=int(cfg.get("episode_min_len", 16)),
        max_episode_len=int(cfg.get("episode_max_len", 0)),
    )


def build_training_components(cfg: DictConfig):
    precision = None
    amp_dtype = str(cfg.get("amp_dtype", "bf16")).lower()
    mix_precision = bool(cfg.get("mix_precision", True))
    if mix_precision:
        precision = "bf16-mixed" if amp_dtype == "bf16" else "16-mixed"

    devices = cfg.get("train_gpus", "auto")
    if isinstance(devices, (list, tuple)):
        devices = list(devices)
    strategy = "ddp_find_unused_parameters_true" if isinstance(devices, list) and len(devices) > 1 else "auto"

    fabric = Fabric(
        accelerator="cuda" if torch.cuda.is_available() else "cpu",
        devices=devices,
        precision=precision,
        strategy=strategy,
    )
    fabric.launch()

    work_dir = resolve_shared_work_dir(fabric=fabric, cfg=cfg)
    if fabric.is_global_zero:
        save_vqvae_configs(work_dir=work_dir, train_cfg=cfg)
    fabric.barrier()

    if not bool(cfg.get("dry", False)) and fabric.is_global_zero:
        wandb.init(
            project=str(cfg.get("project", "MINT-Tokenizer")),
            name=str(cfg.get("name", "lerobot-vae")),
            group=str(cfg.get("group", "lerobot-vae")),
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    align_enable, align_episode_level, dual_stream_enable = _resolve_align_flags(cfg)

    base_batch_size = int(cfg.get("batch_size", 256))
    base_num_workers = int(cfg.get("num_workers", 8))

    stage1_batch_size = int(cfg.get("stage1_batch_size", base_batch_size))
    stage2_batch_size = int(cfg.get("stage2_batch_size", base_batch_size))
    align_batch_size = int(cfg.get("align_batch_size", stage1_batch_size))

    stage1_num_workers = int(cfg.get("stage1_num_workers", base_num_workers))
    stage2_num_workers = int(cfg.get("stage2_num_workers", base_num_workers))
    align_num_workers = int(cfg.get("align_num_workers", stage1_num_workers))

    ld_align_episode = None
    align_preprocess_fn = None

    if dual_stream_enable:
        # Keep baseline reconstruction distribution unchanged in dual-stream mode.
        base_dataset = build_lerobot_base_dataset(cfg)
        horizon = int(cfg.get("horizon", 16))
        preprocess_fn = build_action_preprocess_fn(dataset=base_dataset, cfg=cfg, horizon=horizon)
        ld_train = DataLoader(
            base_dataset,
            batch_size=stage2_batch_size,
            shuffle=True,
            num_workers=stage2_num_workers,
            pin_memory=(fabric.device.type == "cuda"),
        )

        if align_enable and align_episode_level:
            episode_dataset = build_lerobot_episode_dataset(cfg)
            align_preprocess_fn = build_action_preprocess_fn(dataset=episode_dataset.dataset, cfg=cfg, horizon=None)
            ld_align_episode = DataLoader(
                episode_dataset,
                batch_size=align_batch_size,
                shuffle=True,
                num_workers=align_num_workers,
                pin_memory=(fabric.device.type == "cuda"),
                collate_fn=collate_episode_batch,
            )
    else:
        if align_episode_level:
            episode_dataset = build_lerobot_episode_dataset(cfg)
            preprocess_fn = build_action_preprocess_fn(dataset=episode_dataset.dataset, cfg=cfg, horizon=None)
            ld_train = DataLoader(
                episode_dataset,
                batch_size=stage1_batch_size,
                shuffle=True,
                num_workers=stage1_num_workers,
                pin_memory=(fabric.device.type == "cuda"),
                collate_fn=collate_episode_batch,
            )
        else:
            base_dataset = build_lerobot_base_dataset(cfg)
            horizon = int(cfg.get("horizon", 16))
            preprocess_fn = build_action_preprocess_fn(dataset=base_dataset, cfg=cfg, horizon=horizon)
            ld_train = DataLoader(
                base_dataset,
                batch_size=stage2_batch_size,
                shuffle=True,
                num_workers=stage2_num_workers,
                pin_memory=(fabric.device.type == "cuda"),
            )

    vae_wo_ddp = build_vqvae_model_from_config(device=fabric.device, cfg=cfg)

    names, paras, para_groups = filter_params(
        vae_wo_ddp,
        nowd_keys={
            "cls_token",
            "start_token",
            "task_token",
            "cfg_uncond",
            "pos_embed",
            "pos_1LC",
            "pos_start",
            "start_pos",
            "lvl_embed",
            "gamma",
            "beta",
            "ada_gss",
            "moe_bias",
            "scale_mul",
        },
    )

    opt_name = str(cfg.get("opt", "adamw")).lower().strip()
    opt_clz = {
        "adam": partial(torch.optim.AdamW, betas=(0.9, 0.95)),
        "adamw": partial(torch.optim.AdamW, betas=(0.9, 0.95)),
    }[opt_name]
    torch_opt = opt_clz(
        params=para_groups,
        lr=float(cfg.get("lr", 3e-5)),
        weight_decay=float(cfg.get("weight_decay", 0.005)),
    )

    vae_ddp, torch_opt = fabric.setup(vae_wo_ddp, torch_opt)
    if ld_align_episode is not None:
        ld_train, ld_align_episode = fabric.setup_dataloaders(ld_train, ld_align_episode)
    else:
        ld_train = fabric.setup_dataloaders(ld_train)

    mixed_precision_lvl = 2 if (mix_precision and amp_dtype == "bf16") else (1 if mix_precision else 0)
    vae_opt = AmpOptimizer(
        mixed_precision=mixed_precision_lvl,
        optimizer=torch_opt,
        names=names,
        paras=paras,
        grad_clip=float(cfg.get("vclip", 10.0)),
        n_gradient_accumulation=int(cfg.get("ac", 1)),
        fabric=fabric,
    )

    trainer = VQVAETrainer(
        vae_wo_ddp=vae_wo_ddp,
        vae=vae_ddp,
        vae_opt=vae_opt,
        ema_ratio=float(cfg.get("vema", 0.99)),
        is_ema=float(cfg.get("vema", 0.99)) > 0.0,
        dct_loss_weight=float(cfg.get("dct_loss_weight", 0.05)),
        use_dct_loss=bool(cfg.get("use_dct_loss", True)),
        distill_loss_weight=float(cfg.get("distill_loss_weight", 0.1)),
        use_distill_loss=False,  # activated later when entering recon phase
        distill_anneal_epochs=int(cfg.get("distill_anneal_epochs", 0)),
        distill_anneal_end_weight=float(cfg.get("distill_anneal_end_weight", 0.0)),
        augment_table=_load_augment_table(cfg),
    )

    start_ep, start_it = 0, 0
    last_ckpt = None
    latest_ckpt = os.path.join(work_dir, "latest.pth")
    if os.path.isfile(latest_ckpt):
        last_ckpt = latest_ckpt
    else:
        ckpts = sorted(
            [fn for fn in os.listdir(work_dir) if fn.startswith("vae-ckpt-") and fn.endswith(".pth")],
            key=lambda x: os.path.getmtime(os.path.join(work_dir, x)),
            reverse=True,
        ) if os.path.isdir(work_dir) else []
        if ckpts:
            last_ckpt = os.path.join(work_dir, ckpts[0])

    if last_ckpt is not None:
        if fabric.is_global_zero:
            print(f"[auto-resume] loading checkpoint from {last_ckpt}")
        state = torch.load(last_ckpt, map_location="cpu")
        start_ep = int(state.get("epoch", 0))
        start_it = int(state.get("iter", 0))
        tr_state = state.get("trainer", {})
        if tr_state:
            trainer.load_state_dict(tr_state, strict=False)

    iters_train = len(ld_train)
    return (
        work_dir,
        trainer,
        start_ep,
        start_it,
        iters_train,
        ld_train,
        preprocess_fn,
        fabric,
        ld_align_episode,
        align_preprocess_fn,
    )


def train_one_ep(
    ep: int,
    start_it: int,
    cfg: DictConfig,
    dataloader,
    iters_train: int,
    trainer: VQVAETrainer,
    preprocess_fn: Callable,
    fabric: Fabric,
    align_dataloader=None,
    align_preprocess_fn: Optional[Callable] = None,
    train_phase: str = "standard",
):
    me_lg = misc.MetricLogger(delimiter="  ", is_master=fabric.is_global_zero)
    me_lg.add_meter("vlr", misc.SmoothedValue(window_size=1, fmt="{value:.2g}"))
    header = f"[Ep]: [{ep:4d}/{int(cfg.get('epochs', 100))}]"

    g_it, max_it = ep * iters_train, int(cfg.get("epochs", 100)) * iters_train
    align_enable, align_episode_level, dual_stream_enable = _resolve_align_flags(cfg)

    # Compute annealed verb prior weight for this epoch (linear decay from init → 0).
    # When align_verb_anneal_epochs=0 the weight stays constant (backward compatible).
    _verb_alpha_init = float(cfg.get("align_verb_prior_weight", 0.0))
    _verb_anneal_epochs = int(cfg.get("align_verb_anneal_epochs", 0))
    if _verb_anneal_epochs > 0 and _verb_alpha_init > 0.0:
        cur_verb_alpha: float = _verb_alpha_init * max(0.0, 1.0 - ep / _verb_anneal_epochs)
    else:
        cur_verb_alpha = _verb_alpha_init
    text_keys = _parse_text_keys(cfg)
    mask_keys = _parse_action_mask_keys(cfg)
    horizon = int(cfg.get("horizon", 16))
    episode_chunk_size = int(cfg.get("align_chunk_size", horizon))
    episode_chunk_stride = int(cfg.get("align_chunk_stride", max(1, episode_chunk_size // 2)))

    align_every = max(1, int(cfg.get("align_every", 8)))
    align_chunk_budget = int(cfg.get("align_chunk_budget", 0))
    align_inject_weight = float(cfg.get("align_inject_weight", 1.0))
    align_inject_log_every = max(1, int(cfg.get("align_inject_log_every", 5)))
    stage1_log_every = max(1, int(cfg.get("stage1_log_every", align_inject_log_every)))
    align_inject_enabled = (
        dual_stream_enable
        and align_enable
        and align_episode_level
        and (align_dataloader is not None)
        and (align_preprocess_fn is not None)
    )
    align_iter = iter(align_dataloader) if align_inject_enabled else None
    align_inject_count = 0
    align_inject_scale = align_inject_weight * _compute_align_inject_scale(ep, cfg)
    main_use_align = align_enable and not (dual_stream_enable and align_episode_level)

    semantic_phase = str(train_phase).lower().strip() == "semantic_align"
    recon_only_phase = str(train_phase).lower().strip() == "reconstruction_only"
    semantic_use_episode_loader = semantic_phase and bool(cfg.get("stage1_use_episode_loader", True))
    if semantic_phase:
        if semantic_use_episode_loader:
            if not (align_enable and align_episode_level):
                raise RuntimeError("semantic_align phase requires align_enable=true and align_episode_level=true")
            # Stage-1 directly iterates episode dataloader; disable inject-style side stream.
            align_inject_enabled = False
            align_iter = None
        else:
            align_inject_enabled = (
                align_enable
                and align_episode_level
                and (align_dataloader is not None)
                and (align_preprocess_fn is not None)
            )
            if not align_inject_enabled:
                raise RuntimeError(
                    "semantic_align phase requires align_enable=true, align_episode_level=true, and an episode align dataloader."
                )
            align_iter = iter(align_dataloader)

    if recon_only_phase:
        # Reconstruction phase must behave like baseline: no alignment in main pass, no inject pass.
        main_use_align = False
        align_inject_enabled = False
        align_iter = None

    for it, obj in me_lg.log_every(start_it, iters_train, dataloader, 30 if iters_train > 8000 else 5, header):
        g_it = ep * iters_train + it
        if it < start_it:
            continue

        inp = None
        texts = None
        action_mask = None
        chunk_inp = None
        chunk_owners = None

        if not semantic_phase:
            inp = preprocess_fn(obj, fabric.device)

            if align_episode_level and not dual_stream_enable:
                if not isinstance(obj, dict):
                    raise RuntimeError("align_episode_level=True requires dict batch from episode collate.")
                raw_texts = obj.get("task_text", None)
                if isinstance(raw_texts, (list, tuple)):
                    texts = [str(x) for x in raw_texts]
                else:
                    raise RuntimeError("align_episode_level=True requires batch['task_text'] as a list.")

                if "action_mask" not in obj:
                    raise RuntimeError("align_episode_level=True requires batch['action_mask'].")
                action_mask = torch.as_tensor(obj["action_mask"], device=fabric.device)
                if action_mask.dtype != torch.bool:
                    action_mask = action_mask > 0

                chunk_inp, chunk_owner_raw = build_episode_chunks(
                    inp,
                    action_mask,
                    chunk_size=episode_chunk_size,
                    stride=episode_chunk_stride,
                )
                valid_owner_ids = sorted(set(int(x) for x in chunk_owner_raw.detach().cpu().tolist()))
                if len(valid_owner_ids) == 0:
                    raise RuntimeError("No valid owners found for episode-level chunks.")
                texts = [texts[i] for i in valid_owner_ids]

                chunk_owners = torch.empty_like(chunk_owner_raw)
                for new_owner, old_owner in enumerate(valid_owner_ids):
                    chunk_owners[chunk_owner_raw == old_owner] = new_owner
            elif main_use_align:
                if not isinstance(obj, dict):
                    raise RuntimeError("align_enable=True requires dataloader batch to be a dict with text fields.")
                texts = _extract_texts_from_batch(obj, text_keys=text_keys, batch_size=int(inp.shape[0]))
                if texts is None:
                    raise RuntimeError(
                        f"align_enable=True but no text field found in batch. tried keys={text_keys}, "
                        f"available={list(obj.keys())}"
                    )
                action_mask = _extract_action_mask_from_batch(
                    obj,
                    mask_keys=mask_keys,
                    batch_size=int(inp.shape[0]),
                    horizon=horizon,
                    device=fabric.device,
                )

        wp_it = float(cfg.get("vwp", 1)) * iters_train
        min_vlr, max_vlr, min_vwd, max_vwd = lr_wd_annealing(
            str(cfg.get("vsche", "cos")),
            trainer.vae_opt.optimizer,
            float(cfg.get("lr", 3e-5)),
            float(cfg.get("weight_decay", 0.005)),
            float(cfg.get("vwde", 0.0)),
            g_it,
            wp_it,
            max_it,
            wp0=float(cfg.get("vwp0", 0.005)),
            wpe=float(cfg.get("vwpe", 0.3)),
        )

        stepping = (g_it + 1) % int(cfg.get("ac", 1)) == 0

        if semantic_phase:
            stage1_align_every = max(1, int(cfg.get("stage1_align_every", 1)))
            stage1_chunk_budget = int(cfg.get("stage1_align_chunk_budget", align_chunk_budget))
            stage1_loss_scale = float(cfg.get("stage1_loss_scale", 1.0))

            align_log_dict = None
            grad_norm = None
            scale_log2 = None

            if ((it + 1) % stage1_align_every) == 0:
                if semantic_use_episode_loader:
                    align_obj = obj
                else:
                    try:
                        align_obj = next(align_iter)
                    except StopIteration:
                        align_iter = iter(align_dataloader)
                        align_obj = next(align_iter)

                if not isinstance(align_obj, dict):
                    raise RuntimeError("semantic_align phase requires dict batch from episode collate.")

                raw_texts = align_obj.get("task_text", None)
                if not isinstance(raw_texts, (list, tuple)):
                    raise RuntimeError("semantic_align phase requires batch['task_text'] as list.")
                if "action_mask" not in align_obj:
                    raise RuntimeError("semantic_align phase requires batch['action_mask'].")

                episode_texts = [str(x) for x in raw_texts]
                if semantic_use_episode_loader:
                    align_inp = preprocess_fn(align_obj, fabric.device)
                else:
                    align_inp = align_preprocess_fn(align_obj, fabric.device)
                align_action_mask = torch.as_tensor(align_obj["action_mask"], device=fabric.device)
                if align_action_mask.dtype != torch.bool:
                    align_action_mask = align_action_mask > 0

                chunk_inp, chunk_owner_raw = build_episode_chunks(
                    align_inp,
                    align_action_mask,
                    chunk_size=episode_chunk_size,
                    stride=episode_chunk_stride,
                )

                if stage1_chunk_budget > 0 and int(chunk_inp.shape[0]) > stage1_chunk_budget:
                    sel = torch.randperm(int(chunk_inp.shape[0]), device=chunk_inp.device)[:stage1_chunk_budget]
                    chunk_inp = chunk_inp[sel]
                    chunk_owner_raw = chunk_owner_raw[sel]

                valid_owner_ids = sorted(set(int(x) for x in chunk_owner_raw.detach().cpu().tolist()))
                if len(valid_owner_ids) == 0:
                    raise RuntimeError("No valid owners found for semantic-align chunks.")

                episode_texts = [episode_texts[i] for i in valid_owner_ids]
                chunk_owners = torch.empty_like(chunk_owner_raw)
                for new_owner, old_owner in enumerate(valid_owner_ids):
                    chunk_owners[chunk_owner_raw == old_owner] = new_owner

                align_inject_count += 1
                grad_norm, scale_log2, align_log_dict = trainer.train_step_episode_align_only(
                    it=it,
                    g_it=g_it,
                    stepping=stepping,
                    me_lg=me_lg,
                    chunk_inp=chunk_inp,
                    chunk_owners=chunk_owners,
                    episode_texts=episode_texts,
                    loss_scale=stage1_loss_scale,
                    inject_step=align_inject_count,
                    inject_log_every=stage1_log_every,
                    verb_prior_weight_override=cur_verb_alpha,
                )

                if grad_norm is not None:
                    me_lg.update(align_grad_norm=grad_norm)

            me_lg.update(vlr=max_vlr)
            me_lg.update(grad_norm=grad_norm)

            if align_log_dict is not None and tdist.is_available() and tdist.is_initialized():
                for k, v in list(align_log_dict.items()):
                    try:
                        t = torch.tensor(float(v), device=fabric.device)
                        tdist.all_reduce(t, op=tdist.ReduceOp.SUM)
                        align_log_dict[k] = (t / fabric.world_size).item()
                    except Exception:
                        pass

            if (not bool(cfg.get("dry", False))) and fabric.is_global_zero:
                iter_metrics = {
                    "opt/lr_min": min_vlr,
                    "opt/lr_max": max_vlr,
                    "opt/wd_min": min_vwd,
                    "opt/wd_max": max_vwd,
                    "opt/fp16_scale_log2": scale_log2,
                    "opt/grad_norm": grad_norm,
                    "opt/grad_clip": float(cfg.get("vclip", 10.0)),
                    "train_phase": 1.0,
                }
                if align_log_dict is not None:
                    for k, v in align_log_dict.items():
                        iter_metrics[f"align_iter/{k}"] = v
                wandb.log(iter_metrics, step=g_it + 1)

            continue

        if align_episode_level and not dual_stream_enable:
            grad_norm, scale_log2, log_dict = trainer.train_step_episode_align(
                it=it,
                g_it=g_it,
                stepping=stepping,
                me_lg=me_lg,
                chunk_inp=chunk_inp,
                chunk_owners=chunk_owners,
                episode_texts=texts,
                verb_prior_weight_override=cur_verb_alpha,
            )
        elif recon_only_phase:
            if inp is None:
                raise RuntimeError("reconstruction_only phase requires reconstruction inputs")
            grad_norm, scale_log2, log_dict = trainer.train_step(
                it=it,
                g_it=g_it,
                stepping=stepping,
                me_lg=me_lg,
                inp=inp,
                texts=None,
                action_mask=None,
            )
        else:
            if inp is None:
                raise RuntimeError("standard phase requires reconstruction inputs")
            grad_norm, scale_log2, log_dict = trainer.train_step(
                it=it,
                g_it=g_it,
                stepping=stepping,
                me_lg=me_lg,
                inp=inp,
                texts=texts,
                action_mask=action_mask,
            )

        align_log_dict = None
        if align_inject_enabled and align_inject_scale > 0.0 and ((it + 1) % align_every == 0):
            try:
                align_obj = next(align_iter)
            except StopIteration:
                align_iter = iter(align_dataloader)
                align_obj = next(align_iter)

            if not isinstance(align_obj, dict):
                raise RuntimeError("Dual-stream align path requires dict batch from episode collate.")
            raw_texts = align_obj.get("task_text", None)
            if not isinstance(raw_texts, (list, tuple)):
                raise RuntimeError("Dual-stream align path requires batch['task_text'] as list.")
            if "action_mask" not in align_obj:
                raise RuntimeError("Dual-stream align path requires batch['action_mask'].")

            episode_texts = [str(x) for x in raw_texts]
            align_inp = align_preprocess_fn(align_obj, fabric.device)
            align_action_mask = torch.as_tensor(align_obj["action_mask"], device=fabric.device)
            if align_action_mask.dtype != torch.bool:
                align_action_mask = align_action_mask > 0

            chunk_inp, chunk_owner_raw = build_episode_chunks(
                align_inp,
                align_action_mask,
                chunk_size=episode_chunk_size,
                stride=episode_chunk_stride,
            )

            if align_chunk_budget > 0 and int(chunk_inp.shape[0]) > align_chunk_budget:
                sel = torch.randperm(int(chunk_inp.shape[0]), device=chunk_inp.device)[:align_chunk_budget]
                chunk_inp = chunk_inp[sel]
                chunk_owner_raw = chunk_owner_raw[sel]

            valid_owner_ids = sorted(set(int(x) for x in chunk_owner_raw.detach().cpu().tolist()))
            if len(valid_owner_ids) == 0:
                raise RuntimeError("No valid owners found for dual-stream align chunks.")

            episode_texts = [episode_texts[i] for i in valid_owner_ids]
            chunk_owners = torch.empty_like(chunk_owner_raw)
            for new_owner, old_owner in enumerate(valid_owner_ids):
                chunk_owners[chunk_owner_raw == old_owner] = new_owner

            align_inject_count += 1
            align_grad_norm, _, align_log_dict = trainer.train_step_episode_align_only(
                it=it,
                g_it=g_it,
                stepping=stepping,
                me_lg=me_lg,
                chunk_inp=chunk_inp,
                chunk_owners=chunk_owners,
                episode_texts=episode_texts,
                loss_scale=align_inject_scale,
                inject_step=align_inject_count,
                inject_log_every=align_inject_log_every,
                verb_prior_weight_override=cur_verb_alpha,
            )
            if align_grad_norm is not None:
                me_lg.update(align_grad_norm=align_grad_norm)

        me_lg.update(vlr=max_vlr)
        me_lg.update(grad_norm=grad_norm)

        if log_dict is not None and tdist.is_available() and tdist.is_initialized():
            for k, v in list(log_dict.items()):
                try:
                    t = torch.tensor(float(v), device=fabric.device)
                    tdist.all_reduce(t, op=tdist.ReduceOp.SUM)
                    log_dict[k] = (t / fabric.world_size).item()
                except Exception:
                    pass

        if align_log_dict is not None and tdist.is_available() and tdist.is_initialized():
            for k, v in list(align_log_dict.items()):
                try:
                    t = torch.tensor(float(v), device=fabric.device)
                    tdist.all_reduce(t, op=tdist.ReduceOp.SUM)
                    align_log_dict[k] = (t / fabric.world_size).item()
                except Exception:
                    pass

        if (not bool(cfg.get("dry", False))) and fabric.is_global_zero:
            iter_metrics = {
                "opt/lr_min": min_vlr,
                "opt/lr_max": max_vlr,
                "opt/wd_min": min_vwd,
                "opt/wd_max": max_vwd,
                "opt/fp16_scale_log2": scale_log2,
                "opt/grad_norm": grad_norm,
                "opt/grad_clip": float(cfg.get("vclip", 10.0)),
            }
            if log_dict is not None:
                for k, v in log_dict.items():
                    iter_metrics[f"train_iter/{k}"] = v
            if align_log_dict is not None:
                for k, v in align_log_dict.items():
                    iter_metrics[f"align_iter/{k}"] = v
            wandb.log(iter_metrics, step=g_it + 1)

    me_lg.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in me_lg.meters.items()}


def run_vqvae_training(cfg: DictConfig):
    setup(cfg)

    (
        work_dir,
        trainer,
        start_ep,
        start_it,
        iters_train,
        ld_train,
        preprocess_fn,
        fabric,
        ld_align_episode,
        align_preprocess_fn,
    ) = build_training_components(cfg=cfg)
    runtime_cfg_dict = OmegaConf.to_container(build_runtime_vqvae_config(cfg), resolve=True)

    if fabric.is_global_zero:
        print("[SDAT] training starts")

    epochs = int(cfg.get("epochs", 100))
    save_freq = int(cfg.get("save_freq", 20))

    train_strategy = str(cfg.get("train_strategy", "standard")).lower().strip()
    align_only = train_strategy == "align_only"
    recon_only = train_strategy == "recon_only"
    two_stage = train_strategy in {"two_stage", "two_stage_align_recon", "align_then_recon"}
    stage1_max_epochs = int(cfg.get("stage1_align_epochs", 0))
    stage1_min_epochs = int(cfg.get("stage1_min_epochs", stage1_max_epochs if stage1_max_epochs > 0 else 0))
    stage1_target_loss = float(cfg.get("stage1_convergence_target", 0.0))
    stage1_patience = max(1, int(cfg.get("stage1_convergence_patience", 3)))
    stage1_early_switch = bool(cfg.get("stage1_early_switch", True))
    stage1_require_converged = bool(cfg.get("stage1_require_converged", False))
    stage1_freeze_codebook_decoder = bool(cfg.get("stage1_freeze_codebook_decoder", True))

    if two_stage and stage1_max_epochs <= 0:
        raise RuntimeError("two-stage training requires stage1_align_epochs > 0")

    # For two-stage training, derive the recon work_dir from the align work_dir
    # (same timestamp, different phase subfolder).  Named checkpoints are written
    # to the active phase dir; latest.pth stays in work_dir for auto-resume.
    work_dir_recon: Optional[str] = None
    active_ckpt_dir: str = work_dir
    if two_stage:
        _ts = os.path.basename(work_dir)  # timestamp leaf
        _output_name = str(cfg.get("output_name", "")).strip()
        if _output_name:
            work_dir_recon = os.path.join("outputs/sdat", "recon", _output_name, _ts)
        else:
            work_dir_recon = os.path.join("outputs/sdat", "recon", _ts)
        if fabric.is_global_zero:
            os.makedirs(work_dir_recon, exist_ok=True)
        fabric.barrier()
        # If resuming into stage-2, activate recon dir immediately
        if stage1_done and start_ep >= stage1_max_epochs:
            active_ckpt_dir = work_dir_recon

    # recon_only: load model weights from a prior align-only checkpoint (only on first run, not on auto-resume)
    if recon_only and start_ep == 0:
        init_ckpt_path = str(cfg.get("init_from_align_ckpt", "")).strip()
        if init_ckpt_path:
            if os.path.isdir(init_ckpt_path):
                init_ckpt_path = os.path.join(init_ckpt_path, "latest.pth")
            if not os.path.isfile(init_ckpt_path):
                raise FileNotFoundError(f"[recon_only] init_from_align_ckpt not found: {init_ckpt_path}")
            if fabric.is_global_zero:
                print(f"[recon_only] loading align checkpoint from {init_ckpt_path}")
            init_state = torch.load(init_ckpt_path, map_location="cpu")
            tr_state = init_state.get("trainer", {})
            if tr_state:
                # Only load model weights (vae_wo_ddp / vae_ema); skip optimizer state
                # because align optimizer has different param groups (includes text encoder)
                # and would cause "param group size mismatch" if loaded into recon optimizer.
                tr_state.pop("vae_opt", None)
                trainer.load_state_dict(tr_state, strict=False)
                if fabric.is_global_zero:
                    print("[recon_only] model weights loaded from align checkpoint (optimizer skipped)")
            # Snapshot the loaded encoder as frozen teacher (distillation)
            if bool(cfg.get("use_distill_loss", False)):
                from copy import deepcopy
                trainer.use_distill_loss = True
                # snapshot the entire VQVAE so encode_to_latent is available on teacher
                teacher_snap = deepcopy(trainer.vae_wo_ddp).eval().to(fabric.device)
                for p in teacher_snap.parameters():
                    p.requires_grad_(False)
                trainer.teacher_encoder = teacher_snap
                if fabric.is_global_zero:
                    print("[recon_only] teacher encoder snapshot created for distillation")

    stage1_converge_streak = 0
    stage1_done = (not two_stage) or (start_ep >= stage1_max_epochs)
    active_phase = None
    # active_ckpt_dir tracks which directory receives named checkpoints (phase-specific).
    # For two_stage it is already initialised above; for other strategies it stays as work_dir.

    start_time = time.time()
    _interrupted = False
    try:
     for ep in range(start_ep, epochs):
        if align_only:
            ep_phase = "semantic_align"
        elif recon_only:
            ep_phase = "reconstruction_only"
        elif two_stage and (not stage1_done):
            ep_phase = "semantic_align"
        elif two_stage:
            ep_phase = "reconstruction_only"
        else:
            ep_phase = "standard"

        if ep_phase != active_phase:
            _configure_two_stage_phase_modules(
                trainer=trainer,
                phase=ep_phase,
                freeze_codebook_decoder=stage1_freeze_codebook_decoder,
            )
            active_phase = ep_phase
            # Two-stage: when entering recon phase, snapshot encoder as frozen teacher
            if (
                two_stage
                and ep_phase == "reconstruction_only"
                and bool(cfg.get("use_distill_loss", False))
                and trainer.teacher_encoder is None
            ):
                from copy import deepcopy
                trainer.use_distill_loss = True
                # snapshot the entire VQVAE so encode_to_latent is available on teacher
                teacher_snap = deepcopy(trainer.vae_wo_ddp).eval().to(fabric.device)
                for p in teacher_snap.parameters():
                    p.requires_grad_(False)
                trainer.teacher_encoder = teacher_snap
                if fabric.is_global_zero:
                    print("[two_stage] teacher encoder snapshot created at stage-1 → stage-2 transition")
            # Two-stage: switch active checkpoint dir when entering the recon phase
            if two_stage and ep_phase == "reconstruction_only" and work_dir_recon is not None:
                active_ckpt_dir = work_dir_recon
                if fabric.is_global_zero:
                    os.makedirs(active_ckpt_dir, exist_ok=True)
                    save_vqvae_configs(work_dir=active_ckpt_dir, train_cfg=cfg)
                fabric.barrier()
            if fabric.is_global_zero:
                n_trainable = _count_trainable_params(trainer.vae_wo_ddp)
                print(f"[train-phase] epoch={ep} phase={ep_phase} trainable_params={n_trainable}")

        if hasattr(ld_train, "sampler") and hasattr(ld_train.sampler, "set_epoch"):
            ld_train.sampler.set_epoch(ep)
        if ld_align_episode is not None and hasattr(ld_align_episode, "sampler") and hasattr(ld_align_episode.sampler, "set_epoch"):
            ld_align_episode.sampler.set_epoch(ep)

        phase_dataloader = ld_train
        phase_preprocess_fn = preprocess_fn
        phase_align_dataloader = ld_align_episode
        phase_align_preprocess_fn = align_preprocess_fn
        phase_iters_train = len(phase_dataloader)

        if ep_phase == "semantic_align" and bool(cfg.get("stage1_use_episode_loader", True)):
            if ld_align_episode is None or align_preprocess_fn is None:
                raise RuntimeError("stage1_use_episode_loader=true requires episode align dataloader and preprocess fn")
            phase_dataloader = ld_align_episode
            phase_preprocess_fn = align_preprocess_fn
            phase_align_dataloader = None
            phase_align_preprocess_fn = None
            phase_iters_train = len(phase_dataloader)

        # --- Distillation weight annealing (reconstruction phases only) ---
        # w_distill linearly decays from distill_loss_weight_init → distill_anneal_end_weight
        # over distill_anneal_epochs reconstruction epochs.  0 = constant (no annealing).
        if trainer.use_distill_loss and ep_phase == "reconstruction":
            if trainer.distill_anneal_epochs > 0:
                t = trainer._distill_recon_ep  # epochs elapsed in recon phase
                T = trainer.distill_anneal_epochs
                w0 = trainer.distill_loss_weight_init
                w1 = trainer.distill_anneal_end_weight
                new_w = w0 + (w1 - w0) * min(t / T, 1.0)
                trainer.w_distill = float(new_w)
            trainer._distill_recon_ep += 1
            if fabric.is_global_zero:
                print(f"[distill] ep={ep} recon_ep={trainer._distill_recon_ep - 1} "
                      f"w_distill={trainer.w_distill:.4f}")

        stats = train_one_ep(
            ep=ep,
            start_it=start_it if ep == start_ep else 0,
            cfg=cfg,
            dataloader=phase_dataloader,
            iters_train=phase_iters_train,
            trainer=trainer,
            preprocess_fn=phase_preprocess_fn,
            fabric=fabric,
            align_dataloader=phase_align_dataloader,
            align_preprocess_fn=phase_align_preprocess_fn,
            train_phase=ep_phase,
        )

        if two_stage and (not stage1_done) and ep_phase == "semantic_align":
            align_metric = None
            if isinstance(stats, dict):
                if "align_inject_loss_raw" in stats:
                    align_metric = float(stats["align_inject_loss_raw"])
                elif "align_inject_loss" in stats:
                    align_metric = float(stats["align_inject_loss"])
                elif "align_loss_raw" in stats:
                    align_metric = float(stats["align_loss_raw"])
                elif "align_loss" in stats:
                    align_metric = float(stats["align_loss"])

            if stage1_target_loss > 0.0 and align_metric is not None and (ep + 1) >= stage1_min_epochs:
                if align_metric <= stage1_target_loss:
                    stage1_converge_streak += 1
                else:
                    stage1_converge_streak = 0

            reached_max_stage1 = (ep + 1) >= stage1_max_epochs
            reached_target = stage1_target_loss > 0.0 and stage1_converge_streak >= stage1_patience

            if stage1_early_switch and reached_target:
                stage1_done = True
                if fabric.is_global_zero:
                    print(
                        f"[two-stage] stage-1 converged at epoch={ep + 1}, "
                        f"metric={align_metric}, target={stage1_target_loss}, switching to reconstruction_only"
                    )
            elif reached_max_stage1:
                if stage1_require_converged and stage1_target_loss > 0.0 and not reached_target:
                    raise RuntimeError(
                        "stage-1 did not meet convergence target before stage1_align_epochs; "
                        "increase stage1_align_epochs or relax stage1_convergence_target"
                    )
                stage1_done = True
                if fabric.is_global_zero:
                    if stage1_target_loss > 0.0:
                        print(
                            f"[two-stage] stage-1 ended at max epochs ({stage1_max_epochs}); "
                            f"last metric={align_metric}, target={stage1_target_loss}"
                        )
                    print("[two-stage] switching to reconstruction_only phase")

        should_save = (ep + 1) % save_freq == 0 or (ep + 1) == epochs or ep == 0
        if fabric.is_global_zero:
            ckpt_payload = {
                "epoch": ep + 1,
                "iter": 0,
                "trainer": trainer.state_dict(),
                "cfg": OmegaConf.to_container(cfg, resolve=True),
                "vqvae_runtime_cfg": runtime_cfg_dict,
            }

            # latest.pth always lives in work_dir (initial dir) so auto-resume finds it
            # regardless of which phase we are in.
            latest_path = os.path.join(work_dir, "latest.pth")
            torch.save(ckpt_payload, latest_path)

            if should_save:
                # Named checkpoints go to active_ckpt_dir (phase-specific dir)
                ckpt_path = os.path.join(active_ckpt_dir, f"vae-ckpt-{ep + 1}.pth")
                torch.save(ckpt_payload, ckpt_path)
                print(f"[saving ckpt] {ckpt_path}")

                # Also save text adapter weights separately for easy evaluation
                adapter_sd = trainer.vae_wo_ddp.get_text_adapter_state_dict()
                if adapter_sd is not None:
                    adapter_path = os.path.join(active_ckpt_dir, f"text-adapter-ckpt-{ep + 1}.pth")
                    torch.save(adapter_sd, adapter_path)
                    print(f"[saving text-adapter] {adapter_path}")

        fabric.barrier()

        if (not bool(cfg.get("dry", False))) and fabric.is_global_zero:
            epoch_metrics = {f"epoch/{k}": v for k, v in stats.items()}
            wandb.log(epoch_metrics, step=(ep + 1) * iters_train)

        # Deferred interrupt: check flag at epoch boundary (safe point, no NCCL ops in flight).
        if _should_stop:
            _interrupted = True
            if fabric.is_global_zero:
                print(f"[SDAT] stopping after epoch {ep + 1} due to interrupt signal")
            break

    except KeyboardInterrupt:
        _interrupted = True
        if fabric.is_global_zero:
            print("\n[SDAT] training interrupted by user (Ctrl+C)")

    if fabric.is_global_zero:
        total_time = (time.time() - start_time) / 3600.0
        status = "interrupted" if _interrupted else "finished"
        print(f"[SDAT] {status}, total {total_time:.2f}h")

    del stats
    del iters_train, ld_train, ld_align_episode
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if wandb.run is not None:
        wandb.finish()

    if not _interrupted:
        # Normal finish: synchronise all ranks before exiting.
        try:
            fabric.barrier()
        except Exception:
            pass
    else:
        # Interrupted: destroy the process group immediately so NCCL threads
        # don't block the process from exiting.
        try:
            if tdist.is_available() and tdist.is_initialized():
                tdist.destroy_process_group()
        except Exception:
            pass
        sys.exit(0)


# Module-level flag: signal handler sets this to True; training loop checks it at
# epoch boundaries so NCCL collectives are never interrupted mid-operation.
_should_stop: bool = False


def _atexit_cleanup() -> None:
    """Last-resort cleanup: ensure the distributed process group and CUDA contexts
    are released even if the process exits unexpectedly (e.g. OOM, unhandled exception).
    This prevents zombie GPU contexts that show 'No Such Process' in nvidia-smi.
    """
    try:
        if tdist.is_available() and tdist.is_initialized():
            tdist.destroy_process_group()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


atexit.register(_atexit_cleanup)


def _install_sigint_handler() -> None:
    """Install a SIGINT/SIGTERM handler that defers stopping to the next epoch
    boundary instead of immediately raising KeyboardInterrupt.

    Raising KeyboardInterrupt from inside a signal handler can interrupt NCCL
    collective operations (barrier, all_reduce, etc.) mid-flight.  When that
    happens every rank ends up in an inconsistent state: destroy_process_group()
    fails silently, and the CUDA context is never released, leaving a zombie GPU
    context that persists after the process exits.

    The deferred approach:
      1. Handler sets the module-level _should_stop flag and prints a message.
      2. The training loop checks _should_stop after each epoch (a safe point
         where no collective is in progress) and breaks cleanly.
      3. Normal cleanup (destroy_process_group + empty_cache) runs at the end
         of run_vqvae_training, in a coordinated, all-ranks-together fashion.
    """
    global _should_stop

    def _handler(signum, frame):
        global _should_stop
        # Print only on first signal to avoid spamming on repeated Ctrl+C.
        if not _should_stop:
            print("\n[SDAT] interrupt received – finishing current epoch then stopping cleanly…")
        _should_stop = True

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def setup(cfg: DictConfig):
    import warnings

    warnings.simplefilter("ignore")
    lightning.seed_everything(int(cfg.get("seed", 42)))
    _install_sigint_handler()


if __name__ == "__main__":
    raise RuntimeError("Use `python -m SDAT.train` to run VQ-VAE training.")

