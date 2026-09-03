#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_pipeline.sh — Full XAI-Plant experiment pipeline
#
# Runs all five stages in order:
#   1. Train EfficientNet-B3     (4x H100, DDP)
#   2. Train ConvNeXt-Tiny       (4x H100, DDP)
#   3. Generate JSON artifacts   (single GPU)
#   4. Run MLLM reasoning        (single GPU, sequential: Gemma → Qwen)
#   5. Evaluate & save metrics   (CPU / single GPU)
#
# Usage:
#   cd <PROJECT_ROOT>/Experiments
#   bash scripts/run_pipeline.sh | tee pipeline.log
# ─────────────────────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$SCRIPT_DIR")"

cd "$EXP_DIR"
echo "════════════════════════════════════════════════════════════"
echo "  XAI-Plant Full Pipeline"
echo "  Working directory: $PWD"
echo "════════════════════════════════════════════════════════════"

START_TIME=$(date +%s)

# ── Step 1 ────────────────────────────────────────────────────────────────────
echo ""
echo "[1/5] Training EfficientNet-B3 …"
bash "$SCRIPT_DIR/01_train_efficientnet.sh"

# ── Step 2 ────────────────────────────────────────────────────────────────────
echo ""
echo "[2/5] Training ConvNeXt-Tiny …"
bash "$SCRIPT_DIR/02_train_convnext.sh"

# ── Step 3 ────────────────────────────────────────────────────────────────────
echo ""
echo "[3/5] Generating prediction artifacts …"
bash "$SCRIPT_DIR/03_generate_artifacts.sh"

# ── Step 4 ────────────────────────────────────────────────────────────────────
echo ""
echo "[4/5] Running MLLM reasoning (Gemma + Qwen) …"
bash "$SCRIPT_DIR/04_run_mllm.sh"

# ── Step 5 ────────────────────────────────────────────────────────────────────
echo ""
echo "[5/5] Evaluating models …"
bash "$SCRIPT_DIR/05_evaluate.sh"

END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))

echo ""
echo "════════════════════════════════════════════════════════════"
echo "  Pipeline complete in ~${ELAPSED} minutes."
echo "  Key outputs:"
echo "    Checkpoints  → outputs/checkpoints/"
echo "    Artifacts    → outputs/artifacts/_all_artifacts.json"
echo "    MLLM reports → outputs/mllm_reports/{gemma,qwen}/"
echo "    Evaluation   → outputs/evaluation/metrics_summary.json"
echo "════════════════════════════════════════════════════════════"
