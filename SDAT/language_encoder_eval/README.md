# Language Encoder Evaluation (Frozen Encoder Only)

This folder evaluates the frozen language encoder quality before SDAT alignment training.

Scope:
- Token similarity heatmaps
- Token trajectory visualization (PCA)
- Soft-target quality test (global similarity -> soft labels)
- Token discrimination test (linear probe on token embeddings)

Out of scope:
- Projection head (`align_text_proj`) analysis
- Action-side encoder features

## Input Data Format

Use a JSONL file with one sample per line.

Required fields:
- `text`: task instruction
- `group_id`: semantic task group label (used for soft-target retrieval)
- `object_label`: object category label for token probe
- `action_label`: action category label for token probe

Optional fields (for region-level heatmap metrics):
- `prefix_char_end`: integer char index for shared prefix end
- `diverge_char_start`: integer char index where divergence starts
- `id`: sample id string

Example file:
- `SDAT/language_encoder_eval/data/sample_tasks.jsonl`

## Run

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

If your model weights are cached locally, you can add:

```bash
--offline --hf-home /inspire/ssd/project/robot-decision/public/zcd/hf_cache
```

## Outputs

The output directory contains:
- `heatmaps/`: token similarity heatmap images for selected pairs
- `trajectories/token_trajectory_pca.png`: token trajectory plot
- `soft_target/global_similarity.png`: global similarity matrix
- `soft_target/soft_target.png`: soft target matrix
- `token_probe/token_probe_metrics.json`: token probe metrics
- `metrics.json`: all metrics in machine-readable format
- `report.md`: human-readable summary

## Metric Reading Guide

Soft-target quality:
- `similarity_margin = mean_intra_similarity - mean_inter_similarity`
- `soft_target_margin = mean_intra_soft_target - mean_inter_soft_target`
- larger positive values indicate clearer class structure.

Retrieval:
- `top1_retrieval`, `top5_retrieval` are group-based retrieval metrics.

Token probe:
- `accuracy` and `macro_f1` are token-level linear probe metrics.
- values close to random baseline imply weak token-level discriminability.
