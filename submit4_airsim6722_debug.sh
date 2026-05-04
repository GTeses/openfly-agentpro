#!/bin/bash
# 基于 submit4_airsim6722_sanity.sh 的最小 debug 版本：
# 1. 不改训练主链路
# 2. 只打开早期 intent 对齐 debug 输出
# 3. 将步数收短，拿到前几十步信息后可直接停任务

#SBATCH --job-name=openfly_airsim6722_debug
#SBATCH --partition=A800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:a800:4
#SBATCH --mem=300G
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=12:00:00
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
export OPENFLY_INTENT_DEBUG=1
export OPENFLY_INTENT_DEBUG_LIMIT=16

echo "========================================="
echo "Job started at: $(date)"
echo "Working directory: $(pwd)"
echo "Python version: $(python --version)"
echo "Conda env: $CONDA_DEFAULT_ENV"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo "GPU name: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
echo "========================================="

echo "Starting 4-GPU Distributed Training (AirSim-6722 debug run)..."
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
  --intent_loss_weight 0.03 \
  --grid_size 16 \
  --history_frames 2 \
  --epochs 1 \
  --max_steps 50 \
  --global_batch_size 8 \
  --per_device_batch_size 2 \
  --learning_rate 5e-5 \
  --lr_scheduler_type "constant" \
  --warmup_ratio 0.0 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --save_interval 50 \
  --seed 22 \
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
