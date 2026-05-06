
 进行policy批量训练设置
 ```shell
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/lerobot_policy_mint

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

lerobot-train \
  --dataset.repo_id=local/libero \
  --dataset.root=/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
  --policy.type=mint \
  --policy.pretrained_path=huangrm/pi05_base \
  --policy.vqvae_name_or_path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/checkpoints/MINT-tokenizer-libero/ms_vqvae.pth \
  --policy.push_to_hub=false \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.optimizer_lr=3e-5 \
  --policy.scheduler_decay_lr=3e-6 \
  --policy.optimizer_grad_clip_norm=0.5 \
  --steps=2000 \
  --batch_size=4 \
  --num_workers=2 \
  --log_freq=20 \
  --output_dir=./outputs/policy_2k_org_stable_try1 \
  --job_name=policy_2k_org_stable_try1 \
  --policy.repo_id=local/policy_2k_org_stable_try1 | tee outputs/policy_2k_org_stable_try1.log
 ```


运行多核训练命令

 ```shell
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/lerobot_policy_mint

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
accelerate launch \
  --multi_gpu \
  --num_processes=4 \
  $(which lerobot-train) \
  --dataset.repo_id=local/libero \
  --dataset.root=/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
  --policy.type=mint \
  --policy.pretrained_path=huangrm/pi05_base \
  --policy.vqvae_name_or_path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/checkpoints/MINT-tokenizer-libero/ms_vqvae.pth \
  --policy.push_to_hub=false \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.optimizer_lr=3e-5 \
  --policy.scheduler_decay_lr=3e-6 \
  --policy.optimizer_grad_clip_norm=0.5 \
  --steps=2000 \
  --batch_size=4 \
  --num_workers=2 \
  --log_freq=20 \
  --output_dir=./outputs/policy_2k_org_stable_try1 \
  --job_name=policy_2k_org_stable_try1 \
  --policy.repo_id=local/policy_2k_org_stable_try1 | tee outputs/policy_2k_org_stable_try1.log

############ train_org

source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint

mkdir -p outputs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false

# 你已验证单卡 conv 正常，这里保留库优先级避免多进程回退系统库
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
unset LD_PRELOAD

accelerate launch \
  --multi_gpu \
  --num_processes=8 \
  --mixed_precision=bf16 \
  $(which lerobot-train) \
  --dataset.repo_id=local/libero \
  --dataset.root=/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
  --policy.type=mint \
  --policy.pretrained_path=huangrm/pi05_base \
  --policy.vqvae_name_or_path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/h_16_bs_128_cbs_512_cbd_32_ch_48/2026-04-14-10-34-25/vae-ckpt-400.pth \
  --policy.push_to_hub=false \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --steps=40000 \
  --batch_size=32 \
  --log_freq=1000 \
  --save_freq=5000 \
  --output_dir=./outputs/policy_two_stage \
  --job_name=policy_two_stage \
  --policy.repo_id=local/policy_two_stage \
  2>&1 | tee outputs/policy_two_stage.log



#### train_raw

source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/lerobot_policy_mint

mkdir -p outputs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false

# 你已验证单卡 conv 正常，这里保留库优先级避免多进程回退系统库
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
unset LD_PRELOAD

accelerate launch \
  --multi_gpu \
  --num_processes=4 \
  --mixed_precision=bf16 \
  $(which lerobot-train) \
  --dataset.repo_id=local/libero \
  --dataset.root=/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
  --policy.type=mint \
  --policy.pretrained_path=huangrm/pi05_base \
  --policy.vqvae_name_or_path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/recon/recon_distill_anneal/2026-04-26-12-05-27/vae-ckpt-100.pth \
  --policy.push_to_hub=false \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --steps=40000 \
  --batch_size=32 \
  --log_freq=500 \
  --save_freq=4000 \
  --output_dir=./outputs/policy_baseline_distill_anneal \
  --job_name=policy_baseline_distill_anneal \
  --policy.repo_id=local/policy_baseline_distill_anneal \
  2>&1 | tee outputs/policy_baseline_distill_anneal.log

  
#### train_raw_both

source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/lerobot_policy_mint

mkdir -p outputs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false

# 你已验证单卡 conv 正常，这里保留库优先级避免多进程回退系统库
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
unset LD_PRELOAD

accelerate launch \
  --multi_gpu \
  --num_processes=8 \
  --mixed_precision=bf16 \
  $(which lerobot-train) \
  --dataset.repo_id=local/libero \
  --dataset.root=/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
  --policy.type=mint \
  --policy.pretrained_path=huangrm/pi05_base \
  --policy.vqvae_name_or_path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/lerobot_policy_mint/outputs/AAAstageb_framework_align_both_resume_lr1e5_to300k/checkpoints/last/tokenizer.pt \
  --policy.push_to_hub=false \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --steps=60000 \
  --batch_size=16 \
  --log_freq=500 \
  --save_freq=2000 \
  --output_dir=./outputs/BBBpolicy_60k_raw_stable_huangrm_pi05_true_both \
  --job_name=BBBpolicy_60k_raw_stable_huangrm_pi05_true_both \
  --policy.repo_id=local/BBBpolicy_60k_raw_stable_huangrm_pi05_true_both \
  2>&1 | tee outputs/BBBpolicy_60k_raw_stable_huangrm_pi05_true_both.log
 ```

 库自检

 ```bash
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint

# 自动找 PyTorch wheels 自带的 nvidia 库目录
eval "$(
python - <<'PY'
import site, os
keys = {
  "CUDNN_LIB":"nvidia/cudnn/lib",
  "CUBLAS_LIB":"nvidia/cublas/lib",
  "CURAND_LIB":"nvidia/curand/lib",
  "CUFFT_LIB":"nvidia/cufft/lib",
  "CUDA_RUNTIME_LIB":"nvidia/cuda_runtime/lib",
}
found={}
for sp in site.getsitepackages():
  for k,rel in keys.items():
    p=os.path.join(sp,rel)
    if k not in found and os.path.isdir(p):
      found[k]=p
for k,v in found.items():
  print(f'export {k}="{v}"')
PY
)"

export LD_LIBRARY_PATH="$CUDNN_LIB:$CUBLAS_LIB:$CURAND_LIB:$CUFFT_LIB:$CUDA_RUNTIME_LIB:$CONDA_PREFIX/lib"
unset LD_PRELOAD
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 自检：能否正常调用 cudnn
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda :", torch.version.cuda)
print("cudnn:", torch.backends.cudnn.version())
x=torch.randn(8,3,224,224,device='cuda')
w=torch.randn(16,3,3,3,device='cuda')
y=torch.nn.functional.conv2d(x,w,padding=1)
print("conv ok:", float(y.mean()))
PY
```

## eval
```shell


export LD_LIBRARY_PATH=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/envs/mint/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH


# cuDNN 路径修复
export LD_LIBRARY_PATH=$(python -c "import site,os; sp=site.getsitepackages()[0]; print(os.path.join(sp,'nvidia/cudnn/lib'))")":$LD_LIBRARY_PATH"

#离线路径设置
export HF_HUB_CACHE=/inspire/ssd/project/robot-decision/public/zcd/hf_cache/hub
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1




CUDA_VISIBLE_DEVICES=2 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval \
    --policy.path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/policy_verbswap_no_distill/checkpoints/028000/pretrained_model \
    --env.type=libero \
    --env.task=libero_10,libero_object,libero_spatial,libero_goal \
    --eval.batch_size=1 \
    --eval.n_episodes=20 \
    --seed=42 \
    --policy.n_action_steps=4

lerobot-eval \
    --policy.path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/policy_baseline_woDCT_04_26/checkpoints/024000/pretrained_model \
    --env.type=libero \
    --env.task=libero_10,libero_object,libero_spatial,libero_goal \
    --eval.batch_size=1 \
    --eval.n_episodes=20 \
    --seed=42 \
    --policy.n_action_steps=4

lerobot-eval \
    --policy.path=huangrm/MINT-libero \
    --env.type=libero \
    --env.task=libero_10,libero_object,libero_spatial,libero_goal \
    --eval.batch_size=1 \
    --eval.n_episodes=2 \
    --seed=42 \
    --policy.n_action_steps=4

############ offline_eval






# 无头渲染修复（两选一，优先试 egl）
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

lerobot-eval \
    --policy.path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/policy_baseline_woDCT_04_26/checkpoints/024000/pretrained_model \
    --env.type=libero \
    --env.task=libero_10 \
    --eval.batch_size=1 \
    --eval.n_episodes=2 \
    --seed=42 \
    --policy.n_action_steps=4

############ Multi_eval

source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT

CUDNN=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/envs/mint/lib/python3.12/site-packages/nvidia/cudnn/lib
CKPT=outputs/policy_baseline_woDCT_04_26/checkpoints/028000/pretrained_model

CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval --policy.path=$CKPT --env.type=libero --env.task=libero_10 \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=42 --policy.n_action_steps=4 \
  &

CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval --policy.path=$CKPT --env.type=libero --env.task=libero_object \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=42 --policy.n_action_steps=4 \
  &

CUDA_VISIBLE_DEVICES=2 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval --policy.path=$CKPT --env.type=libero --env.task=libero_spatial \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=42 --policy.n_action_steps=4 \
  &

CUDA_VISIBLE_DEVICES=3 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval --policy.path=$CKPT --env.type=libero --env.task=libero_goal \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=42 --policy.n_action_steps=4 \
  &

wait && echo "=== All done ===" && \
grep -h "success" outputs/eval_woDCT_028k/*.log 2>/dev/null || \
grep -h "episode" outputs/eval_woDCT_028k/*.log 2>/dev/null | tail -4

```

## 等待 tokenizer 训练完成后自动启动 policy 训练

在已有的 tmux session 中直接粘贴运行（无需新建 session）：

```bash

CKPT=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/recon/recon_verbswap_adapter_distill_anneal/2026-04-28-09-36-15/vae-ckpt-100.pth
until [ -f "$CKPT" ]; do echo "waiting... $(date '+%H:%M:%S')"; sleep 120; done
echo ">>> checkpoint found, starting policy training"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=4,5,6,7
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
unset LD_PRELOAD

accelerate launch \
  --multi_gpu \
  --num_processes=4 \
  --mixed_precision=bf16 \
  $(which lerobot-train) \
  --dataset.repo_id=local/libero \
  --dataset.root=/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
  --policy.type=mint \
  --policy.pretrained_path=huangrm/pi05_base \
  --policy.vqvae_name_or_path=$CKPT \
  --policy.push_to_hub=false \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --steps=40000 \
  --batch_size=32 \
  --log_freq=500 \
  --save_freq=4000 \
  --output_dir=./outputs/policy_verbswap_distill_anneal \
  --job_name=policy_verbswap_distill_anneal \
  --policy.repo_id=local/policy_verbswap_distill_anneal \
  2>&1 | tee outputs/policy_verbswap_distill_anneal.log
```