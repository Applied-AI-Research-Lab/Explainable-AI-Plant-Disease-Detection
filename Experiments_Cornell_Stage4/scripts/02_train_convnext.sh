#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# 02 — Train ConvNeXt-Tiny on Cornell dataset  (3-class: EB/LB/SE)
#
# Run after EfficientNet-B3 is done (or in parallel on different GPU sets):
#   cd <PROJECT_ROOT>/Experiments_Cornell_Dataset_Stage4
#   bash scripts/02_train_convnext.sh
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
echo "Starting ConvNeXt-Tiny training on ${NUM_GPUS}x GPU …"
echo "Dataset: Cornell (3-class: EB / LB / SE)"

torchrun \
    --nproc_per_node=${NUM_GPUS} \
    --master_port=29501 \
    train.py \
    --model convnext_tiny

echo "✓  ConvNeXt-Tiny training complete."
echo "   Best checkpoint → outputs/checkpoints/convnext_tiny/best.pth"