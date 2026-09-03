#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_pipeline.sh — End-to-end pipeline for the Cornell dataset (3-class)
#
# Executes all phases in sequence:
#   00  Download & prepare dataset (if not already present)
#   01  Train EfficientNet-B3
#   02  Train ConvNeXt-Tiny
#   03  Generate JSON prediction artifacts
#   04  Run MLLM reasoning (Gemma + Qwen)
#   05  Evaluate all models
#   06  Deep analysis for paper insights
#
# Usage:
#   cd <PROJECT_ROOT>/Experiments_Cornell_Dataset_Stage4
#   bash scripts/run_pipeline.sh
#
# To skip MLLM reasoning (Phase 3) and only evaluate vision models:
#   SKIP_MLLM=1 bash scripts/run_pipeline.sh
#
# To skip dataset download (if already prepared):
#   SKIP_DOWNLOAD=1 bash scripts/run_pipeline.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$SCRIPT_DIR")"

cd "$EXP_DIR"
echo "Working directory: $PWD"
echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  XAI-Plant Cornell Dataset — Full Pipeline"
echo "  3-class: Early_Blight / Late_Blight / Septoria_Leaf_Spot"
echo "══════════════════════════════════════════════════════════════"
echo ""

# ── Phase 0: Download & prepare dataset ──────────────────────────────────────
if [ "${SKIP_DOWNLOAD:-0}" = "1" ]; then
    echo "▸ Phase 0: SKIPPED (SKIP_DOWNLOAD=1)"
else
    echo "▸ Phase 0: Downloading & preparing dataset …"
    bash scripts/download_datasets.sh
fi
echo ""

# ── Phase 1: Train CNN perceptual experts ──────────────────────────────────
echo "▸ Phase 1a: Training EfficientNet-B3 …"
bash scripts/01_train_efficientnet.sh

echo ""
echo "▸ Phase 1b: Training ConvNeXt-Tiny …"
bash scripts/02_train_convnext.sh

# ── Phase 2: Generate JSON artifacts ───────────────────────────────────────
echo ""
echo "▸ Phase 2: Generating prediction artifacts …"
bash scripts/03_generate_artifacts.sh

# ── Phase 3: MLLM cognitive reasoning ───────────────────────────────────────
if [ "${SKIP_MLLM:-0}" = "1" ]; then
    echo ""
    echo "▸ Phase 3: SKIPPED (SKIP_MLLM=1)"
else
    echo ""
    echo "▸ Phase 3: Running MLLM reasoning …"
    bash scripts/04_run_mllm.sh
fi

# ── Phase 4: Evaluation ─────────────────────────────────────────────────────
echo ""
echo "▸ Phase 4: Evaluating all models …"
bash scripts/05_evaluate.sh

# ── Phase 5: Deep analysis ───────────────────────────────────────────────────
echo ""
echo "▸ Phase 5: Running deep analysis …"
bash scripts/06_analysis.sh

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  ✓  Pipeline complete!"
echo "══════════════════════════════════════════════════════════════"