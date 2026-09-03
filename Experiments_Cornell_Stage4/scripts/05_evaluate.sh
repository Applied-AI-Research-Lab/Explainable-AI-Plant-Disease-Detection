#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# 05 — Evaluate all models and produce the metrics summary + confusion matrices
#
# Requires: outputs/artifacts/_all_artifacts.json  (step 03)
# MLLM results are included if present (step 04).
#
# Usage:
#   cd <PROJECT_ROOT>/Experiments_Cornell_Dataset_Stage4
#   bash scripts/05_evaluate.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$SCRIPT_DIR")"

cd "$EXP_DIR"
echo "Working directory: $PWD"
echo "Running evaluation (Cornell 3-class) …"

python evaluate.py

echo ""
echo "✓  Results saved to outputs/evaluation/"
echo "   metrics_summary.json"
echo "   confusion_matrix_efficientnet_b3.png"
echo "   confusion_matrix_convnext_tiny.png"
echo "   classification_report_*.txt"