#!/bin/bash
#SBATCH --job-name=openfly_lora_4gpu      # 作业名称
#SBATCH --partition=A800                  # 使用 A800 队列
#SBATCH --nodes=1                         # 节点数
#SBATCH --ntasks-per-node=1               # 每节点任务数
#SBATCH --cpus-per-task=7                # CPU 核心数（4卡需要更多CPU处理数据）
#SBATCH --gres=gpu:a800:4                 # 【修改】申请 4 块 A800 80G
#SBATCH --mem=300G
#SBATCH --output=%j.out                   # 标准输出文件
#SBATCH --error=%j.err                    # 错误输出文件
#SBATCH --time=48:00:00                   # 【修改】正式训练时间给足
#SBATCH --mail-type=END,FAIL              # 邮件通知
#SBATCH --mail-user=2250033@tongji.edu.cn # ← 替换为你的邮箱

# ============================================
# 环境配置
# ============================================
echo "Loading conda environment..."
source /share/home/u20526/anaconda3/etc/profile.d/conda.sh
conda activate openfly
cd /share/home/u20526/gtb/OpenFly-Platform

# 设置环境变量（与单卡相同）
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARNING
export NCCL_IB_DISABLE=0
export OMP_NUM_THREADS=4
export TF_CPP_MIN_LOG_LEVEL=2
export TF_ENABLE_ONEDNN_OPTS=0
# 不要设置CUDA_VISIBLE_DEVICES，torchrun会自动分配
# === 👇 【新增】对抗 CPU OOM 的终极魔法 👇 ===

# 1. 强制 glibc 将 PyTorch 释放的临时内存立刻还给操作系统！(这是关键)
export MALLOC_TRIM_THRESHOLD_=0

# 2. 限制 TensorFlow 数据集管道(TFDS)的预加载内存上限，最大只允许使用 2GB！
export TF_DATA_AUTOTUNE_MAX_BUFFER_SIZE=2147483648

# ============================================
# ============================================
# 打印环境信息
# ============================================
echo "========================================="
echo "Job started at: $(date)"
echo "Working directory: $(pwd)"
echo "Python version: $(python --version)"
echo "Conda env: $CONDA_DEFAULT_ENV"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo "GPU name: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
echo "========================================="

# ============================================
# 运行 4 卡分布式 LoRA 微调
# ============================================
echo "Starting 4-GPU Distributed Training (LoRA)..."
echo "========================================="

# ⚠️ 注意：必须用 torchrun 而非 python！（因为使用了 FSDP）
torchrun --standalone --nnodes=1 --nproc-per-node=4 train/train.py \
  --data_root_dir "/share/home/u20526/gtb/OpenFly-Platform/tfds_data_output" \
  --run_root_dir "/share/home/u20526/gtb/OpenFly-Platform/runs" \
  --data_mix "vln_mix" \
  --pretrained_checkpoint "/share/home/u20526/gtb/OpenFly-Platform/models/openfly-agent-7b" \
  --use_lora "true" \
  --lora_r 64 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --lora_target_modules "all" \
  --grid_size 16 \
  --history_frames 2 \
  --epochs 3 \
  --max_steps 4500 \
  --global_batch_size 8 \
  --per_device_batch_size 2 \
  --learning_rate 2e-4 \
  --lr_scheduler_type "constant" \
  --warmup_ratio 0.0 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --save_interval 500 \
  --seed 7 \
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