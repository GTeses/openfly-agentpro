#!/bin/bash

#SBATCH --job-name=eval_x38t2r1
#SBATCH --partition=A800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:a800:1
#SBATCH --mem=120G
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=24:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=2250033@tongji.edu.cn

RUN_DIR="/ssdfs/datahome/u20526/ofdataset/runs/n0+b8+x38turn2r1"

echo "Loading conda environment..."
source /share/home/u20526/anaconda3/etc/profile.d/conda.sh
conda activate openfly
cd /share/home/u20526/gtb/OpenFly-Platform

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=2
export TF_ENABLE_ONEDNN_OPTS=0
export TOKENIZERS_PARALLELISM=false

# Eval defaults:
# - load LoRA + dataset_statistics from the run directory
# - keep the clean action/nav eval path
# - do not write test_vis videos unless you explicitly want them
export OPENFLY_RUN_DIR="${RUN_DIR}"
export OPENFLY_LOAD_LORA=1
export OPENFLY_LOAD_CUSTOM_STATS=1
export OPENFLY_UNNORM_KEY=vln
export OPENFLY_SHOW_INTENT_HEAD=0
export OPENFLY_USE_INTENT_PARSE=0
export OPENFLY_FORCE_GENERATIVE_INTENT_PARSE=0
export OPENFLY_SAVE_EVAL_VIDEO=0

echo "========================================="
echo "Job started at: $(date)"
echo "Working directory: $(pwd)"
echo "Run dir: ${RUN_DIR}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-auto}"
echo "========================================="

python train/myeval.py

echo "========================================="
echo "Job finished at: $(date)"
echo "========================================="
