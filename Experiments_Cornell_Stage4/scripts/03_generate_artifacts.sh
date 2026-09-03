#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# 03 — Generate JSON prediction artifacts from both fine-tuned vision models
#
# Requires both checkpoints to exist:
#   outputs/checkpoints/efficientnet_b3/best.pth
#   outputs/checkpoints/convnext_tiny/best.pth
#
# Usage:
#   cd <PROJECT_ROOT>/Experiments_Cornell_Dataset_Stage4
#   bash scripts/03_generate_artifacts.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$SCRIPT_DIR")"

cd "$EXP_DIR"
echo "Working directory: $PWD"
echo "Generating prediction artifacts (Cornell 3-class) …"

# Single GPU is sufficient for inference
CUDA_VISIBLE_DEVICES=0 python generate_artifacts.py

echo "✓  Artifacts saved to outputs/artifacts/"