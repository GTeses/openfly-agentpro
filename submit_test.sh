#!/bin/bash
#SBATCH --job-name=openfly_cot_verify      # 作业名称
#SBATCH --partition=A800                   # 使用 A800 队列
#SBATCH --nodes=1                          # 节点数
#SBATCH --ntasks-per-node=1                # 每节点任务数
#SBATCH --cpus-per-task=7                 # CPU 核心数（1 卡*12=12）
#SBATCH --gres=gpu:a800:1                  # GPU 资源（1 块 A800 80G 卡）
#SBATCH --output=%j.out                    # 标准输出文件（%j=作业 ID）
#SBATCH --error=%j.err                     # 错误输出文件
#SBATCH --time=2:00:00                     # 运行时间（2 小时，快速验证）
#SBATCH --mail-type=END,FAIL               # 邮件通知
#SBATCH --mail-user=2250033@tongji.edu.cn  # ← 替换为你的邮箱

# ============================================
# 环境配置
# ============================================
echo "Loading conda environment..."
source /share/home/u20526/anaconda3/etc/profile.d/conda.sh

# 激活你的 openfly 环境
conda activate openfly

# 进入你的项目目录
cd /share/home/u20526/gtb/OpenFly-Platform

# 设置环境变量
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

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
echo "GPU name: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")')"
echo "========================================="

# ============================================
# 运行快速验证训练（只跑 200 步）
# ============================================
echo "Starting CoT Quick Verification (200 steps)..."
echo "========================================="

python train/train.py \
  --data_root_dir /share/home/u20526/gtb/OpenFly-Platform/tfds_data_output \
  --run_root_dir /share/home/u20526/gtb/OpenFly-Platform/runs \
  --data_mix vln_mix \
  --pretrained_checkpoint /share/home/u20526/gtb/OpenFly-Platform/models/openfly-agent-7b \
  --grid_size 16 \
  --history_frames 2 \
  --epochs 1 \
  --max_steps 200 \
  --global_batch_size 8 \
  --per_device_batch_size 8 \
  --learning_rate 1e-5 \
  --lr_scheduler_type constant \
  --warmup_ratio 0.0 \
  --save_interval 100 \
  --seed 7 \
  --freeze_vision_backbone true \
  --freeze_llm_backbone true \
  --unfreeze_last_llm_layer true \
  --enable_gradient_checkpointing true \
  --enable_mixed_precision_training true \
  --expected_world_size 1 \
  --image_aug false

echo "========================================="
echo "Job finished at: $(date)"
echo "========================================="