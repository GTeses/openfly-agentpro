#!/bin/bash
# Stage B: joint balanced training resumed from Stage A.

#SBATCH --job-name=of_x39b
#SBATCH --partition=A800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:a800:4
#SBATCH --mem=300G
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=42:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=2250033@tongji.edu.cn

RUN_ROOT="/ssdfs/datahome/u20526/ofdataset/runs"
TFDS_ROOT="/ssdfs/datahome/u20526/ofdataset/tfdspool"
RESUME_FROM="${RUN_ROOT}/n0+b8+x39poola"
RUN_ID_OVERRIDE="n0+b8+x39poolb"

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
echo "Resume source: ${RESUME_FROM}"
echo "New run id: ${RUN_ID_OVERRIDE}"
echo "TFDS root: ${TFDS_ROOT}"
echo "Curriculum: stage_b"
echo "========================================="

torchrun --standalone --nnodes=1 --nproc-per-node=4 train/train.py \
  --data_root_dir "${TFDS_ROOT}" \
  --run_root_dir "${RUN_ROOT}" \
  --run_id_override "${RUN_ID_OVERRIDE}" \
  --data_mix "vln_mix" \
  --turn_bucket_curriculum "stage_b" \
  --shuffle_buffer_size 16384 \
  --pretrained_checkpoint "/share/home/u20526/gtb/OpenFly-Platform/models/openfly-agent-7b" \
  --use_lora "true" \
  --resume_from "${RESUME_FROM}" \
  --resume_max_steps_is_delta "true" \
  --lora_r 16 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --lora_target_modules "q_proj,k_proj,v_proj,o_proj" \
  --num_intent_classes 3 \
  --intent_loss_weight 0.04 \
  --event_loss_weight 0.03 \
  --grid_size 16 \
  --history_frames 2 \
  --epochs 2 \
  --max_steps 3500 \
  --global_batch_size 32 \
  --per_device_batch_size 8 \
  --learning_rate 5e-5 \
  --lr_scheduler_type "constant" \
  --warmup_ratio 0.0 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --save_interval 3500 \
  --seed 392 \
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
