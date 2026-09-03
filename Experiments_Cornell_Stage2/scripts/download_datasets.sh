#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# download_datasets.sh — Download and prepare the Cornell plant disease dataset
#
# Downloads Stage2_original_frames.zip from Google Cloud Storage, extracts it
# into DatasetReal/, and renames the class folders from short codes to
# descriptive PlantDoc-style names:
#   EB → Early_Blight
#   LB → Late_Blight
#   SE → Septoria_Leaf_Spot
#
# The zip contains a folder "Stage2_copy" with subfolders EB/, LB/, SE/
# (and a disease/ subfolder with the same structure).
#
# After this script completes, the layout is:
#   DatasetReal/
#     Stage2_copy/
#       Early_Blight/         *.png
#       Late_Blight/          *.png
#       Septoria_Leaf_Spot/   *.png
#       disease/
#         Early_Blight/       *.png
#         Late_Blight/        *.png
#         Septoria_Leaf_Spot/ *.png
#       timeStamp.csv
#       readme.txt
#
# Usage:
#   cd <PROJECT_ROOT>
#   bash Experiments_Cornell_Dataset/scripts/download_datasets.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

# Resolve project root (parent of the Experiments_Cornell_Dataset/ directory)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

GCS_URL="<CORNELL_STAGE2_URL>/Stage2_original_frames.zip"
ZIP_PATH="${PROJECT_ROOT}/Stage2_original_frames.zip"
TARGET_DIR="${PROJECT_ROOT}/DatasetReal"

echo "══════════════════════════════════════════════════════════════"
echo "  Downloading Cornell plant disease dataset from Google Cloud"
echo "══════════════════════════════════════════════════════════════"
echo "  Project root : ${PROJECT_ROOT}"
echo "  Source URL    : ${GCS_URL}"
echo "  Target        : ${TARGET_DIR}/Stage2_copy/"
echo ""

# ── Check if dataset already exists ──────────────────────────────────────────
STAGE2_PATH="${TARGET_DIR}/Stage2_copy"
if [ -d "${STAGE2_PATH}" ] && [ "$(ls -A "${STAGE2_PATH}" 2>/dev/null)" ]; then
    echo "  [INFO] ${STAGE2_PATH} already exists and is not empty."
    read -p "  Overwrite? (y/N) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "  Aborted. Existing dataset left untouched."
        exit 0
    fi
    echo "  Removing existing dataset …"
    rm -rf "${STAGE2_PATH}"
fi

# ── Ensure target directory exists ───────────────────────────────────────────
mkdir -p "${TARGET_DIR}"

# ── Download ──────────────────────────────────────────────────────────────────
echo "  Downloading Stage2_original_frames.zip …"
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

# ── Rename class folders: codes → descriptive names ───────────────────────────
# The zip produces Stage2_copy/ with EB/, LB/, SE/ subfolders.
# We also rename inside Stage2_copy/disease/ if it exists.

rename_class_folders() {
    local base_dir="$1"
    if [ ! -d "${base_dir}" ]; then
        return
    fi
    echo "  Renaming class folders in ${base_dir} …"

    if [ -d "${base_dir}/EB" ]; then
        mv "${base_dir}/EB" "${base_dir}/Early_Blight"
        echo "    EB  → Early_Blight"
    fi
    if [ -d "${base_dir}/LB" ]; then
        mv "${base_dir}/LB" "${base_dir}/Late_Blight"
        echo "    LB  → Late_Blight"
    fi
    if [ -d "${base_dir}/SE" ]; then
        mv "${base_dir}/SE" "${base_dir}/Septoria_Leaf_Spot"
        echo "    SE  → Septoria_Leaf_Spot"
    fi
}

rename_class_folders "${STAGE2_PATH}"
rename_class_folders "${STAGE2_PATH}/disease"

# ── Cleanup ───────────────────────────────────────────────────────────────────
rm -f "${ZIP_PATH}"
echo "  Removed temporary Stage2_original_frames.zip"

# ── Verify ────────────────────────────────────────────────────────────────────
EB_COUNT=$(find "${STAGE2_PATH}/Early_Blight" -type f -name "*.png" 2>/dev/null | wc -l)
LB_COUNT=$(find "${STAGE2_PATH}/Late_Blight" -type f -name "*.png" 2>/dev/null | wc -l)
SE_COUNT=$(find "${STAGE2_PATH}/Septoria_Leaf_Spot" -type f -name "*.png" 2>/dev/null | wc -l)
TOTAL=$((EB_COUNT + LB_COUNT + SE_COUNT))

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  ✓  Cornell dataset ready"
echo "     Early_Blight:        ${EB_COUNT} images"
echo "     Late_Blight:         ${LB_COUNT} images"
echo "     Septoria_Leaf_Spot:  ${SE_COUNT} images"
echo "     Total:               ${TOTAL} images"
echo "     Location: ${STAGE2_PATH}/"
echo "══════════════════════════════════════════════════════════════"