#!/bin/bash
# Continue temporal-intent LoRA training in 1k-step chunks.
# Continue the full-state LoRA chain from x345kfs.
# `--max_steps 1000` means "train 1000 more steps" when `--resume_from` is set.

#SBATCH --job-name=of_x346kfs
#SBATCH --partition=A800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:a800:4
#SBATCH --mem=300G
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=18:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=2250033@tongji.edu.cn

RESUME_FROM="/ssdfs/datahome/u20526/ofdataset/runs/n0+b8+x345kfs"
RUN_ROOT="/ssdfs/datahome/u20526/ofdataset/runs"
RUN_ID_OVERRIDE="n0+b8+x346kfs"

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
export OPENFLY_DEBUG_TRAINABLE_PARAMS=1
export OPENFLY_DEBUG_PURE_INTENT_BACKWARD=1

echo "========================================="
echo "Job started at: $(date)"
echo "Working directory: $(pwd)"
echo "Resume source: ${RESUME_FROM}"
echo "New run id: ${RUN_ID_OVERRIDE}"
echo "========================================="

torchrun --standalone --nnodes=1 --nproc-per-node=4 train/train.py \
  --data_root_dir "/ssdfs/datahome/u20526/ofdataset/tfdsnoany45" \
  --run_root_dir "${RUN_ROOT}" \
  --data_mix "vln_mix" \
  --pretrained_checkpoint "/share/home/u20526/gtb/OpenFly-Platform/models/openfly-agent-7b" \
  --use_lora "true" \
  --resume_from "${RESUME_FROM}" \
  --resume_max_steps_is_delta "true" \
  --run_id_override "${RUN_ID_OVERRIDE}" \
  --lora_r 16 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --lora_target_modules "q_proj,k_proj,v_proj,o_proj" \
  --num_intent_classes 3 \
  --intent_loss_weight 0.1 \
  --grid_size 16 \
  --history_frames 2 \
  --epochs 2 \
  --max_steps 1000 \
  --global_batch_size 32 \
  --per_device_batch_size 8 \
  --learning_rate 5e-5 \
  --lr_scheduler_type "constant" \
  --warmup_ratio 0.0 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --save_interval 1000 \
  --seed 3466 \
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
