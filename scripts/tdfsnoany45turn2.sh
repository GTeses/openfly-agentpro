#!/usr/bin/env bash
set -euo pipefail

# Build the NO_ANY_45 turn2 TFDS shard with the existing VLN builder.
# Notes:
# - Output root stays under TFDS_DATA_DIR, exactly like the previous pipeline.
# - The physical TFDS folder name is still `vln/1.0.0` because the builder name
#   has not been renamed on purpose. This keeps the training side stable.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export CUDA_VISIBLE_DEVICES=""

# Keep the output location unchanged. Override outside if the server uses another root.
export TFDS_DATA_DIR="${TFDS_DATA_DIR:-${ROOT_DIR}/tensorflow_dataset}"
export OPENFLY_DATA_ROOT="${OPENFLY_DATA_ROOT:-${ROOT_DIR}/uav_vln_data}"
export OPENFLY_TRAIN_JSON="${OPENFLY_TRAIN_JSON:-${ROOT_DIR}/openflydataset/train_noany45_turn2.json}"
export OPENFLY_TFDS_DATASET_NAME="${OPENFLY_TFDS_DATASET_NAME:-tdfsnoany45turn2}"

echo "[TFDS] ROOT_DIR=${ROOT_DIR}"
echo "[TFDS] TFDS_DATA_DIR=${TFDS_DATA_DIR}"
echo "[TFDS] OPENFLY_DATA_ROOT=${OPENFLY_DATA_ROOT}"
echo "[TFDS] OPENFLY_TRAIN_JSON=${OPENFLY_TRAIN_JSON}"
echo "[TFDS] OPENFLY_TFDS_DATASET_NAME=${OPENFLY_TFDS_DATASET_NAME}"

python "${ROOT_DIR}/scripts/build_vln_tfds_cpu.py"

echo "[TFDS] Build finished. Dataset root remains under: ${TFDS_DATA_DIR}/vln/1.0.0"
