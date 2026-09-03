#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# 06 — Run deep analysis (agreement, override, arbitration benefit, etc.)
#
# Requires: outputs/artifacts/_all_artifacts.json  (step 03)
# MLLM results are included if present (step 04).
#
# Usage:
#   cd <PROJECT_ROOT>/Experiments_Cornell_Dataset_Stage4
#   bash scripts/06_analysis.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$SCRIPT_DIR")"

cd "$EXP_DIR"
echo "Working directory: $PWD"
echo "Running deep analysis (Cornell 3-class) …"

python analysis.py

echo ""
echo "✓  Analysis complete."