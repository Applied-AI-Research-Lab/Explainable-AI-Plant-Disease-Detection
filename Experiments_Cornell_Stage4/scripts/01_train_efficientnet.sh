#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# 01 — Train EfficientNet-B3 on Cornell dataset  (3-class: EB/LB/SE)
#
# Run from the server:
#   cd <PROJECT_ROOT>/Experiments_Cornell_Dataset_Stage4
#   bash scripts/01_train_efficientnet.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$SCRIPT_DIR")"

cd "$EXP_DIR"
echo "Working directory: $PWD"

# Auto-detect number of available GPUs
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$NUM_GPUS" -eq 0 ]; then
    echo "[ERROR] No GPUs detected by nvidia-smi. Check CUDA driver installation."
    exit 1
fi
echo "Starting EfficientNet-B3 training on ${NUM_GPUS}x GPU …"
echo "Dataset: Cornell (3-class: EB / LB / SE)"

torchrun \
    --nproc_per_node=${NUM_GPUS} \
    --master_port=29500 \
    train.py \
    --model efficientnet_b3

echo "✓  EfficientNet-B3 training complete."
echo "   Best checkpoint → outputs/checkpoints/efficientnet_b3/best.pth"