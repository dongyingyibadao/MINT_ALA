# SDAT Training Guide

This document covers:
- Training strategies and commands
- Verb-aware soft target mixing
- **谓词专注对比学习实验（正负样本 vs 显式注入对照）**
- Language encoder diagnostics
- GPU 僵尸进程处理

## Environment Setup

```bash
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT
```

Entry point: `python -m SDAT.train --config-name train`

Main files: `SDAT/train.py`, `SDAT/core.py`, `SDAT/trainer.py`, `SDAT/configs/train.yaml`

## GPU 僵尸进程处理

训练被 Ctrl+C 中断（尤其是 DDP/NCCL 多卡训练）后，GPU 显存可能无法正常释放，表现为：
- `nvidia-smi` 显示某张卡利用率 100% 或显存占用异常高
- 新训练启动时 NCCL 初始化卡死
- `nvidia-smi` 进程列表中的 PID 在 `/proc` 中已不存在（孤儿进程）

**标准处理步骤：**

**Step 1：查看各 GPU 上的进程**

```bash
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
```

**Step 2：检查进程是否真实存在**

```bash
ls /proc/<PID> 2>/dev/null && echo "exists" || echo "zombie/orphan"
```

若输出 `zombie/orphan`，说明进程已死但 GPU driver context 未释放，直接跳 Step 4。

**Step 3：如果进程仍存在，先尝试正常 kill**

```bash
kill -15 <PID>   # SIGTERM，等 3 秒
kill -9  <PID>   # 若未响应，再强杀
```

**Step 4：用 fuser 清理 GPU 设备上的所有残留 context**

```bash
# 查看持有该 GPU 的所有进程
fuser /dev/nvidia<N>

# 强制释放（N 为 GPU 编号，如 0/1/2/3）
fuser -k /dev/nvidia<N>
```

例如清理 GPU 2：
```bash
fuser -k /dev/nvidia2
```

**Step 5：确认已释放**

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
```

所有卡的 `memory.used` 应回落到 < 100 MiB（仅 driver 保留）。

**注意：** `fuser -k /dev/nvidia<N>` 会同时杀掉所有使用该卡的进程，包括 `keep_multi_gpu_alive`。
清理后重新启动 keep-alive 脚本和训练即可。

## Training Strategies

`train_strategy` controls the training pipeline. The three alignment flags (`align_enable`,
`align_episode_level`, `dual_stream_enable`) are **auto-inferred** from the strategy — you
don't need to set them manually:

| `train_strategy` | 自动推断 | 说明 |
|---|---|---|
| `standard` | 读取 yaml 中的 flag | 基线重建；可选手动开启 align |
| `align_only` | 三个 flag 全部 = true | 仅语义对齐，冻结 codebook/decoder |
| `recon_only` | 三个 flag 全部 = false | 仅重建，从 align checkpoint 初始化 |
| `two_stage_align_recon` | 三个 flag 全部 = true | stage-1 对齐 → stage-2 重建，自动切换 |

### 1) 基线训练（standard，无对齐）

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  output_name=baseline_woDCT \
  train_strategy=standard \
  epochs=100 \
  save_freq=20 \
  use_dct_loss=false \
  2>&1 | tee outputs/tokenizer_baseline_woDCT.log
```

### 2) 仅语义对齐训练（align_only）

训练 encoder 的语义对齐能力。Codebook + Decoder 冻结，只优化 encoder + projection head。

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  train_strategy=align_only \
  output_name=align_only_baseline \
  epochs=300 \
  align_verb_prior_weight=0.0 \
  align_text_adapter_enable=false \
  save_freq=40 \
  align_batch_size=8 align_num_workers=8 \
  episode_temporal_stride=1 \
  align_chunk_size=16 align_chunk_stride=4 \
  2>&1 | tee outputs/align_only_baseline_04_26.log
```

启用 verb-aware soft target + 语言侧 adapter + 退火（推荐组合）:

```bash
  align_verb_file=SDAT/encoder_eval/verb_groups.json \
  align_verb_prior_weight=0.5 \
  align_verb_prior_temperature=0.1 \
  align_verb_anneal_epochs=200 \
  align_text_adapter_enable=true \
  align_text_adapter_bottleneck_dim=128
```

说明：
- 前 200 epoch verb prior 从 0.5 线性退火至 0；adapter 同步被动学习谓词区分能力
- 退火结束后 adapter 本身具备谓词专注，verb prior 自然消退
- 每个 `save_freq` checkpoint 会同时保存 `text-adapter-ckpt-N.pth` 用于单独评测

#### verb_adapter_run1：300 epoch align-only + adapter + 退火（可直接运行）

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  train_strategy=align_only \
  output_name=verb_adapter_run1 \
  epochs=300 \
  save_freq=40 \
  align_batch_size=8 align_num_workers=8 \
  episode_temporal_stride=1 \
  align_chunk_size=16 align_chunk_stride=4 \
  align_verb_file=SDAT/encoder_eval/verb_groups.json \
  align_verb_prior_weight=0.6 \
  align_verb_prior_temperature=0.1 \
  align_verb_anneal_epochs=200 \
  align_text_adapter_enable=true \
  align_text_adapter_bottleneck_dim=128 \
  2>&1 | tee outputs/sdat/align/verb_adapter_run1.log
```

输出路径：`outputs/sdat/align/verb_adapter_run1/<timestamp>/`  
每 40 epoch 保存：
- `vae-ckpt-N.pth`：完整模型（用于 recon_only 初始化）
- `text-adapter-ckpt-N.pth`：语言侧权重（adapter + text_proj，用于独立评测）

### 3) 仅重建训练（recon_only，从 align checkpoint 初始化）

从已训好的对比学习 encoder 权重出发，只训练 decoder + codebook（encoder 已具备语义结构）。
`init_from_align_ckpt` 支持直接指定 `.pth` 文件或目录（目录时自动读取 `latest.pth`）。

#### 3a) 无蒸馏（纯重建）

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  train_strategy=recon_only \
  output_name=recon_no_distill_verb \
  init_from_align_ckpt=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/h_16_bs_128_cbs_512_cbd_32_ch_48/contractive_learning_verb/vae-ckpt-300.pth \
  epochs=100 \
  batch_size=128 num_workers=8 \
  save_freq=25 \
  2>&1 | tee outputs/sdat/recon/recon_no_distill_verb.log
```

#### 3b) 蒸馏重建（恒定权重）

Encoder 用 align checkpoint 初始化后保持对齐空间不偏离（teacher = align 快照）。
适合重建 epoch 较少、不想引入额外超参的情况。

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  train_strategy=recon_only \
  output_name=recon_distill_const \
  init_from_align_ckpt=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/align/align_only_baseline/2026-04-26-10-46-25/vae-ckpt-300.pth \
  use_distill_loss=true \
  distill_loss_weight=0.1 \
  distill_anneal_epochs=0 \
  epochs=100 \
  batch_size=128 num_workers=8 \
  save_freq=25 \
  2>&1 | tee outputs/sdat/recon/recon_distill_const.log
```

#### 3c) 蒸馏重建（线性退火，推荐）

初期强约束 encoder 不偏离对齐表示，后期放松让 encoder 配合 codebook 微调。
`distill_anneal_epochs` 建议与 `epochs` 保持一致（全程退火）；`distill_anneal_end_weight`
设为一个小正值（如 0.01）而非 0，避免约束完全消失。

训练日志每 epoch 打印 `[distill] ep=N recon_ep=N w_distill=0.XXXX`，可实时观察退火进度。

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  train_strategy=recon_only \
  output_name=recon_verb_distill_anneal \
  init_from_align_ckpt=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/h_16_bs_128_cbs_512_cbd_32_ch_48/contractive_learning_verb/vae-ckpt-300.pth \
  use_distill_loss=true \
  distill_loss_weight=0.2 \
  distill_anneal_epochs=100 \
  distill_anneal_end_weight=0.01 \
  epochs=100 \
  batch_size=128 num_workers=8 \
  save_freq=25 \
  2>&1 | tee outputs/sdat/recon/recon_verb_distill_anneal.log
```

蒸馏参数说明：

| 参数 | 说明 | 建议值 |
|---|---|---|
| `use_distill_loss` | 是否开启蒸馏 | `true` |
| `distill_loss_weight` | 初始蒸馏权重 $w_0$ | 0.1 ~ 0.2 |
| `distill_anneal_epochs` | 退火总 epoch 数（0=不退火） | 与 `epochs` 相同 |
| `distill_anneal_end_weight` | 退火终点权重 $w_1$ | 0.01 |

退火公式：$w(t) = w_0 + (w_1 - w_0) \cdot \min(t/T, 1)$，$t$ 为当前重建 epoch 数。


### 4) 两阶段联合训练（two_stage_align_recon）

一条命令自动完成 stage-1 对齐 → stage-2 重建。

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  train_strategy=two_stage_align_recon \
  epochs=400 \
  stage1_align_epochs=300 \
  save_freq=40 \
  align_batch_size=8 align_num_workers=8 \
  batch_size=128 num_workers=8 \
  episode_temporal_stride=1 \
  align_chunk_size=16 align_chunk_stride=4 \
  2>&1 | tee outputs/two_stage_train.log
```

### Policy 训练 & 评测

```bash
# 训练 policy
lerobot-train \
  --dataset.repo_id=HuggingFaceVLA_cus/libero \
  --policy.type=mint \
  --output_dir=./outputs/mint_policy \
  --policy.pretrained_path=huangrm/pi05_base \
  --policy.vqvae_name_or_path=<path/to/sdat/checkpoint> \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --steps=10000 \
  --batch_size=32

# 评测
lerobot-eval \
  --policy.path=outputs/mint_policy/checkpoints/last/pretrained_model \
  --policy.vqvae_name_or_path=<path/to/sdat/checkpoint> \
  --env.type=libero \
  --env.task=libero_10,libero_object,libero_spatial,libero_goal \
  --eval.batch_size=1 --eval.n_episodes=2 --seed=42 --policy.n_action_steps=4
```

## Key Configuration Parameters

### 通用参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `train_strategy` | `standard` / `align_only` / `recon_only` / `two_stage_align_recon` | `standard` |
| `epochs` | 总训练 epoch 数 | 100 |
| `save_freq` | checkpoint 保存间隔 | 20 |
| `batch_size` | 基线/重建阶段 batch size | 128 |
| `lr` | 学习率 | 3e-5 |

### 语义对齐参数（align_only / two_stage 使用）

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `align_batch_size` | 对齐 dataloader batch size | 128 |
| `align_chunk_size` | episode chunking 窗口长度 | 16 |
| `align_chunk_stride` | chunk 滑动步长 | 4 |
| `align_seq_weight` | 对齐 loss 权重 | 0.1 |
| `align_seq_temperature` | pair logits 温度 | 0.07 |
| `align_soft_label_temperature` | BGE soft target 温度 | 0.07 |
| `align_verb_file` | verb_groups.json 路径（空=禁用） | "" |
| `align_verb_prior_weight` | verb prior 混合权重 α | 0.0 |
| `align_verb_prior_temperature` | verb softmax 温度 | 0.1 |
| `align_verb_anneal_epochs` | verb prior 线性退火到 0 的 epoch 数（0=不退火） | 0 |
| `align_text_adapter_enable` | 开启语言侧可训练 adapter（VerbAwareTextAdapter） | false |
| `align_text_adapter_bottleneck_dim` | adapter 瓶颈层维度 | 128 |

### Stage-1 控制参数（align_only / two_stage 使用）

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `stage1_align_epochs` | stage-1 最大 epoch 数（仅 two_stage） | 20 |
| `stage1_freeze_codebook_decoder` | stage-1 冻结 quantizer+decoder | true |
| `stage1_use_episode_loader` | stage-1 用 episode loader 迭代 | true |
| `stage1_loss_scale` | stage-1 loss 缩放系数 | 1.0 |
| `stage1_log_every` | stage-1 日志间隔 | 1 |

### recon_only 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `init_from_align_ckpt` | 对齐 checkpoint 路径 | "" |

### 蒸馏参数（recon_only / two_stage 重建阶段使用）

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `use_distill_loss` | 是否开启 encoder 蒸馏 | `false` |
| `distill_loss_weight` | 初始蒸馏权重 $w_0$ | 0.1 |
| `distill_anneal_epochs` | 退火总 epoch 数（0 = 不退火，恒定） | 0 |
| `distill_anneal_end_weight` | 退火终点权重 $w_1$ | 0.01 |

## Language Encoder Diagnostics (Frozen Encoder)
provides meaningful structure for supervision.

Toolkit location:
- `SDAT/language_encoder_eval/README.md`

Quick start:

```bash
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT

python -m SDAT.language_encoder_eval.evaluate \
  --data-file SDAT/language_encoder_eval/data/sample_tasks.jsonl \
  --output-dir outputs/language_encoder_eval \
  --model-name BAAI/bge-large-en-v1.5 \
  --batch-size 16 \
  --max-length 64 \
  --soft-label-temperature 0.07 \
  --num-heatmap-pairs 8 \
  --trajectory-samples 12
```

This frozen-encoder-only suite includes:
- token similarity heatmaps
- token trajectory visualization (PCA)
- soft-target quality test (global similarity -> soft labels)


## Verb-Aware Soft Target Mixing

BGE (and most sentence encoders) are **noun-dominant**: tasks sharing the same object
but different verbs get high similarity, while same-verb-different-object pairs are
under-weighted. The verb-aware mechanism injects an explicit verb prior to fix this.

### How it works

$$\text{soft\_targets} = (1-\alpha) \cdot \text{softmax}(S_\text{BGE}/\tau) + \alpha \cdot \text{softmax}(S_\text{verb}/\tau_v)$$

Where:
- $S_\text{BGE}$: cosine similarity from frozen BGE projections (existing)
- $S_\text{verb}$: cosine similarity from boolean atomic-verb vectors
- $\alpha$: `align_verb_prior_weight` (0 = pure BGE, backward compatible)
- $\tau_v$: `align_verb_prior_temperature`

### Step 1: Extract verb groups from task descriptions

The LLM-based extraction script automatically identifies atomic verb phrases
and handles subsumption (e.g. "put" → ["pick_up", "place"]).

```bash
python -m SDAT.encoder_eval.extract_verbs \
  --task-ref SDAT/encoder_eval/task_reference.json \
  --output   SDAT/encoder_eval/verb_groups.json \
  --api-key  <YOUR_API_KEY> \
  --base-url https://apicz.boyuerichdata.com/v1 \
  --model    gpt-4o
```

Output format (`verb_groups.json`):
```json
{
  "atomic_verbs": ["close", "open", "pick_up", "place", "push", "put", "turn_on"],
  "task_verbs": {
    "pick up the book and place it on the shelf": ["pick_up", "place"],
    "open the drawer and put the fork inside": ["open", "put"],
    ...
  },
  "subsumption": [
    {"short_verb": "put", "equivalent_to": ["pick_up", "place"], "reason": "..."}
  ]
}
```

### Step 2: Enable verb-aware training

Add these parameters to your training config or command-line overrides:

```yaml
align_verb_file: SDAT/encoder_eval/verb_groups.json
align_verb_prior_weight: 0.3     # α ∈ [0,1]; start with 0.2-0.4
align_verb_prior_temperature: 0.1 # lower = sharper verb-based soft targets
```

When `align_verb_file` is empty or `align_verb_prior_weight` is 0, behavior is
identical to the original pure-BGE soft targets (fully backward compatible).

### Design notes

- **Atomic verbs as boolean vectors**: Each task is mapped to a binary vector over
  the global verb vocabulary. Cosine similarity between these vectors gives the verb prior.
- **Subsumption expansion**: "put X on Y" automatically expands to `[pick_up, place]`
  so it correctly matches tasks with explicit pick-and-place decomposition.
- **Graceful fallback**: If a task text is not found in the verb table, its verb
  vector is zero. If *all* tasks in a batch are unknown, verb mixing is skipped entirely.
---

## 谓词专注对比学习实验：正负样本 vs 显式注入

### 背景与目标

**两个**独立的谓词专注机制，可以单独或组合开关：

| 机制 | 控制参数 | 作用位置 |
|---|---|---|
| **显式谓词注入**（verb prior） | `align_verb_prior_weight` | 修改 InfoNCE 的 soft_targets 矩阵 |
| **谓词正负样本增强**（verb-swap aug） | `augment_table_path` | 独立的 `pref_loss` 项（分层偏好损失） |

        # 存储所有结果**关闭显式注入，仅依靠谓词替换正负样本对比学习，让 adapter 自主学习谓词区分能力**。

### Step 0：准备增强表（一次性，已生成可跳过）

```bash
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT

python -m SDAT.text_augment.build_table \
  --tasks_parquet /inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero/meta/tasks.parquet \
  --output SDAT/text_augment/augment_table.json \
  --max_neg_per_level 1
# 输出：SDAT/text_augment/augment_table.json（40 条任务，每条 2 个难度梯度的谓词替换负样本）
```

### Step 1：align_only — 谓词正负样本 + adapter（无显式注入）

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3,4,5,6,7] \
  train_strategy=align_only \
  output_name=verbswap_adapter_noprior \
  epochs=300 \
  save_freq=40 \
  align_batch_size=8 align_num_workers=8 \
  episode_temporal_stride=1 \
  align_chunk_size=16 align_chunk_stride=4 \
  align_verb_prior_weight=0.0 \
  align_text_adapter_enable=true \
  align_text_adapter_bottleneck_dim=128 \
  augment_table_path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/SDAT/text_augment/augment_table.json \
  2>&1 | tee outputs/sdat/align/verbswap_adapter_noprior.log
```

**关键参数说明：**
- `align_verb_prior_weight=0.0` — 关闭显式 verb prior，soft_targets 退化为纯 BGE 软标签
- `align_text_adapter_enable=true` — 开启语言侧可训练 adapter
- `augment_table_path=...` — 启用谓词替换正负样本，增加 `pref_loss` 项

### Step 2（对照组）：align_only — 显式注入 + adapter（无正负样本）

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  train_strategy=align_only \
  output_name=verbprior_adapter_noswap \
  epochs=300 \
  save_freq=40 \
  align_batch_size=8 align_num_workers=8 \
  episode_temporal_stride=1 \
  align_chunk_size=16 align_chunk_stride=4 \
  align_verb_file=SDAT/encoder_eval/verb_groups.json \
  align_verb_prior_weight=0.4 \
  align_verb_prior_temperature=0.1 \
  align_verb_anneal_epochs=200 \
  align_text_adapter_enable=true \
  align_text_adapter_bottleneck_dim=128 \
  2>&1 | tee outputs/sdat/align/verbprior_adapter_noswap.log
```

### Step 3（组合组）：显式注入 + 正负样本增强（全开）

```bash
TOKENIZERS_PARALLELISM=false \
HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m SDAT.train --config-name train \
  train_gpus=[0,1,2,3] \
  train_strategy=align_only \
  output_name=verbswap_verbprior_combined \
  epochs=300 \
  save_freq=40 \
  align_batch_size=8 align_num_workers=8 \
  episode_temporal_stride=1 \
  align_chunk_size=16 align_chunk_stride=4 \
  align_verb_file=SDAT/encoder_eval/verb_groups.json \
  align_verb_prior_weight=0.4 \
  align_verb_prior_temperature=0.1 \
  align_verb_anneal_epochs=200 \
  align_text_adapter_enable=true \
  align_text_adapter_bottleneck_dim=128 \
  augment_table_path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/SDAT/text_augment/augment_table.json \
  2>&1 | tee outputs/sdat/align/verbswap_verbprior_combined.log
```

### 实验对照矩阵

| 实验名 | verb prior | verb-swap aug | adapter | 预期效果 |
|---|---|---|---|---|
| `verbswap_adapter_noprior` | ✗ | ✓ | ✓ | **纯正负样本学习谓词区分** |
| `verbprior_adapter_noswap` | ✓（退火） | ✗ | ✓ | 显式注入 + adapter 蒸馏谓词 |
| `verbswap_verbprior_combined` | ✓（退火） | ✓ | ✓ | 两种机制叠加 |
| `verb_adapter_run1`（已有） | ✓（退火） | ✗ | ✓ | 原始 adapter 对照 |

### 评测（训练完成后）

```bash
# 评测语言侧 adapter 的谓词区分能力
python -m SDAT.encoder_eval.verb_sim_probe \
  --ckpt outputs/sdat/align/verbswap_adapter_noprior/<timestamp>/text-adapter-ckpt-300.pth \
  --model_name BAAI/bge-large-en-v1.5
```

### pref_loss 监控

训练过程中会额外输出 `align_pref_loss` 指标（wandb 或 log 文件中可见）。正常训练时该值应随 epoch 逐渐下降，趋近 0。
