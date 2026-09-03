#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# 04 — Run MLLM reasoning (Gemma 4 E4B and Qwen3.5 4B)
#
# Requires: outputs/artifacts/_all_artifacts.json  (step 03)
# Each model is run sequentially on a single GPU (≥ 40 GB VRAM recommended).
#
# Usage:
#   cd <PROJECT_ROOT>/Experiments_Cornell_Dataset_Stage4
#   bash scripts/04_run_mllm.sh
#
# To run only one model:
#   CUDA_VISIBLE_DEVICES=0 python run_mllm_reasoning.py --model gemma
#   CUDA_VISIBLE_DEVICES=0 python run_mllm_reasoning.py --model qwen
# ─────────────────────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$SCRIPT_DIR")"

cd "$EXP_DIR"
echo "Working directory: $PWD"

# ── Gemma 4 E4B ──────────────────────────────────────────────────────────────
echo ""
echo "Running Gemma 4 E4B reasoning …"
CUDA_VISIBLE_DEVICES=0 python run_mllm_reasoning.py --model gemma
echo "✓  Gemma reports saved to outputs/mllm_reports/gemma/"

# ── Qwen3.5 4B ───────────────────────────────────────────────────────────────
echo ""
echo "Running Qwen3.5 4B reasoning …"
CUDA_VISIBLE_DEVICES=0 python run_mllm_reasoning.py --model qwen
echo "✓  Qwen reports saved to outputs/mllm_reports/qwen/"