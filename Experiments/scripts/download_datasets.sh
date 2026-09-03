#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# download_datasets.sh — Download and extract the PlantDoc dataset from GCS
#
# Downloads Datasets.zip from Google Cloud Storage and extracts it into
# the project root, creating a Datasets/ folder with train/ and test/ subdirs.
#
# Usage:
#   cd <PROJECT_ROOT>
#   bash Experiments/scripts/download_datasets.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

# Resolve project root (parent of the Experiments/ directory)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

GCS_URL="<DATASET_URL>/Datasets.zip"
ZIP_PATH="${PROJECT_ROOT}/Datasets.zip"
TARGET_DIR="${PROJECT_ROOT}"

echo "════════════════════════════════════════════════════════════"
echo "  Downloading PlantDoc dataset from Google Cloud Storage"
echo "════════════════════════════════════════════════════════════"
echo "  Project root : ${PROJECT_ROOT}"
echo "  Source URL    : ${GCS_URL}"
echo "  Target        : ${TARGET_DIR}/Datasets/"
echo ""

# ── Check if Datasets/ already exists ────────────────────────────────────────
if [ -d "${TARGET_DIR}/Datasets" ] && [ "$(ls -A "${TARGET_DIR}/Datasets" 2>/dev/null)" ]; then
    echo "  [INFO] Datasets/ already exists and is not empty."
    read -p "  Overwrite? (y/N) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "  Aborted. Existing Datasets/ folder left untouched."
        exit 0
    fi
    echo "  Removing existing Datasets/ folder …"
    rm -rf "${TARGET_DIR}/Datasets"
fi

# ── Download ──────────────────────────────────────────────────────────────────
echo "  Downloading Datasets.zip …"
curl -L -o "${ZIP_PATH}" "${GCS_URL}"

# Verify the download succeeded
if [ ! -s "${ZIP_PATH}" ]; then
    echo "  [ERROR] Download failed — file is empty or missing."
    exit 1
fi

ZIP_SIZE=$(du -h "${ZIP_PATH}" | cut -f1)
echo "  Downloaded: ${ZIP_SIZE}"

# ── Extract ───────────────────────────────────────────────────────────────────
echo "  Extracting to ${TARGET_DIR} …"
unzip -o -q "${ZIP_PATH}" -d "${TARGET_DIR}"

# ── Cleanup ───────────────────────────────────────────────────────────────────
rm -f "${ZIP_PATH}"
echo "  Removed temporary Datasets.zip"

# ── Verify ────────────────────────────────────────────────────────────────────
TRAIN_COUNT=$(find "${TARGET_DIR}/Datasets/train" -type f \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) 2>/dev/null | wc -l)
TEST_COUNT=$(find "${TARGET_DIR}/Datasets/test" -type f \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) 2>/dev/null | wc -l)
TRAIN_CLASSES=$(find "${TARGET_DIR}/Datasets/train" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | wc -l)
TEST_CLASSES=$(find "${TARGET_DIR}/Datasets/test" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | wc -l)

echo ""
echo "════════════════════════════════════════════════════════════"
echo "  ✓  Dataset ready"
echo "     Train: ${TRAIN_COUNT} images across ${TRAIN_CLASSES} class folders"
echo "     Test : ${TEST_COUNT} images across ${TEST_CLASSES} class folders"
echo "     Location: ${TARGET_DIR}/Datasets/"
echo "════════════════════════════════════════════════════════════"