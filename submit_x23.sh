#!/bin/bash
# x23: 在 x21 的保守设置上，轻微增强 intent 学习信号，并提高本地 batch 统计稳定性。
# 1. 继续使用 6722 clean AirSim TFDS（vln）
# 2. 继续使用五类 scheme-A intent
# 3. 保持保守 LoRA，只把 intent_loss_weight 提到 0.05
# 4. per-device batch 从 2 提到 4，观察 intent 指标是否更稳定

#SBATCH --job-name=openfly_x23
#SBATCH --partition=A800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:a800:4
#SBATCH --mem=300G
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=48:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=2250033@tongji.edu.cn

echo "Loading conda environment..."
source /share/home/u20526/anaconda3/etc/profile.d/conda.sh
conda activate openfly
cd /share/home/u20526/gtb/OpenFly-Platform

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARNING
export NCCL_IB_DISABLE=0
export OMP_NUM_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
export TF_ENABLE_ONEDNN_OPTS=0
export MALLOC_TRIM_THRESHOLD_=0
export MALLOC_ARENA_MAX=2
export TF_DATA_AUTOTUNE_MAX_BUFFER_SIZE=2147483648
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "========================================="
echo "Job started at: $(date)"
echo "Working directory: $(pwd)"
echo "Python version: $(python --version)"
echo "Conda env: $CONDA_DEFAULT_ENV"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo "GPU name: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
echo "========================================="

echo "Starting 4-GPU Distributed Training (x23)..."
echo "========================================="

torchrun --standalone --nnodes=1 --nproc-per-node=4 train/train.py \
  --data_root_dir "/ssdfs/datahome/u20526/ofdataset/tfds_data_output" \
  --run_root_dir "/share/home/u20526/gtb/OpenFly-Platform/runs" \
  --data_mix "vln_mix" \
  --pretrained_checkpoint "/share/home/u20526/gtb/OpenFly-Platform/models/openfly-agent-7b" \
  --use_lora "true" \
  --lora_r 16 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --lora_target_modules "q_proj,k_proj,v_proj,o_proj" \
  --num_intent_classes 5 \
  --intent_loss_weight 0.05 \
  --grid_size 16 \
  --history_frames 2 \
  --epochs 2 \
  --max_steps 1500 \
  --global_batch_size 16 \
  --per_device_batch_size 4 \
  --learning_rate 5e-5 \
  --lr_scheduler_type "constant" \
  --warmup_ratio 0.0 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --save_interval 1500 \
  --seed 23 \
  --image_aug "false" \
  --freeze_vision_backbone "true" \
  --freeze_llm_backbone "true" \
  --unfreeze_last_llm_layer "false" \
  --enable_gradient_checkpointing "true" \
  --enable_mixed_precision_training "true" \
  --expected_world_size 4

echo "========================================="
echo "Job finished at: $(date)"
echo "========================================="
