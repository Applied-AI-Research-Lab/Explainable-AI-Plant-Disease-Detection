#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# download_datasets.sh — Download and prepare the Cornell Stage4 plant disease
#                         dataset (~40 GB, uploaded in 3 batches)
#
# Downloads three separate zip files from Google Cloud Storage:
#   EB.zip → Early_Blight
#   LB.zip → Late_Blight
#   SE.zip → Septoria_Leaf_Spot
#
# Each zip extracts to a folder named EB/, LB/, or SE/ respectively.
# The script renames them to descriptive PlantDoc-style names and moves
# all images into a single unified directory:
#   DatasetReal/Stage4_copy/
#     Early_Blight/        *.png
#     Late_Blight/         *.png
#     Septoria_Leaf_Spot/  *.png
#
# Usage:
#   cd <PROJECT_ROOT>
#   bash Experiments_Cornell_Dataset_Stage4/scripts/download_datasets.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

# Resolve project root (parent of the Experiments_Cornell_Dataset_Stage4/ directory)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

GCS_BASE="<CORNELL_STAGE4_URL>"
TARGET_DIR="${PROJECT_ROOT}/DatasetReal/Stage4_copy"
TMP_DIR="${PROJECT_ROOT}/DatasetReal/_stage4_downloads"

echo "══════════════════════════════════════════════════════════════"
echo "  Downloading Cornell Stage4 plant disease dataset from GCS"
echo "  (~40 GB total, 3 zip files)"
echo "══════════════════════════════════════════════════════════════"
echo "  Project root : ${PROJECT_ROOT}"
echo "  Target       : ${TARGET_DIR}/"
echo ""

# ── Check if dataset already exists ──────────────────────────────────────────
if [ -d "${TARGET_DIR}" ] && [ "$(ls -A "${TARGET_DIR}" 2>/dev/null)" ]; then
    echo "  [INFO] ${TARGET_DIR} already exists and is not empty."
    read -p "  Overwrite? (y/N) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "  Aborted. Existing dataset left untouched."
        exit 0
    fi
    echo "  Removing existing dataset …"
    rm -rf "${TARGET_DIR}"
fi

# ── Ensure directories exist ─────────────────────────────────────────────────
mkdir -p "${TARGET_DIR}"
mkdir -p "${TMP_DIR}"

# ── Mapping: zip URL | extracted folder | descriptive class name ─────────────
DOWNLOADS=(
    "${GCS_BASE}/EB.zip|EB|Early_Blight"
    "${GCS_BASE}/LB.zip|LB|Late_Blight"
    "${GCS_BASE}/SE.zip|SE|Septoria_Leaf_Spot"
)

for entry in "${DOWNLOADS[@]}"; do
    IFS='|' read -r URL EXTRACTED_FOLDER CLASS_NAME <<< "$entry"
    ZIP_FILENAME=$(basename "$URL")
    ZIP_PATH="${TMP_DIR}/${ZIP_FILENAME}"

    echo "──────────────────────────────────────────────────────────────"
    echo "  Downloading ${ZIP_FILENAME} …"
    echo "  URL: ${URL}"
    echo "──────────────────────────────────────────────────────────────"

    curl -L -o "${ZIP_PATH}" "${URL}"

    # Verify the download succeeded
    if [ ! -s "${ZIP_PATH}" ]; then
        echo "  [ERROR] Download failed for ${ZIP_FILENAME} — file is empty or missing."
        exit 1
    fi

    ZIP_SIZE=$(du -h "${ZIP_PATH}" | cut -f1)
    echo "  Downloaded: ${ZIP_SIZE}"

    # ── Extract ──────────────────────────────────────────────────────────────
    EXTRACT_DIR="${TMP_DIR}/${EXTRACTED_FOLDER}_extracted"
    mkdir -p "${EXTRACT_DIR}"
    echo "  Extracting ${ZIP_FILENAME} → ${EXTRACT_DIR} …"
    unzip -o -q "${ZIP_PATH}" -d "${EXTRACT_DIR}"

    # ── Locate the image folder ──────────────────────────────────────────────
    # The zip may extract directly to EB/ or to a nested folder.
    # We search for the extracted folder name at any depth.
    SOURCE_DIR=$(find "${EXTRACT_DIR}" -type d -name "${EXTRACTED_FOLDER}" | head -1)

    if [ -z "${SOURCE_DIR}" ]; then
        # Fallback: if the folder name isn't found, use the extract dir itself
        # (in case the zip contains images directly without a wrapping folder)
        echo "  [WARN] Folder '${EXTRACTED_FOLDER}' not found in archive."
        echo "         Using extraction root: ${EXTRACT_DIR}"
        SOURCE_DIR="${EXTRACT_DIR}"
    fi

    echo "  Source folder: ${SOURCE_DIR}"

    # ── Move images to the unified target with descriptive name ──────────────
    DEST_DIR="${TARGET_DIR}/${CLASS_NAME}"
    mkdir -p "${DEST_DIR}"

    echo "  Moving images → ${DEST_DIR} …"
    # Copy all image files (preserving subfolder structure if any)
    find "${SOURCE_DIR}" -type f \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.bmp" \) \
        -exec cp {} "${DEST_DIR}/" \;

    IMG_COUNT=$(find "${DEST_DIR}" -type f \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.bmp" \) | wc -l)
    echo "  ✓ ${CLASS_NAME}: ${IMG_COUNT} images"

    # ── Cleanup per-batch temp files ─────────────────────────────────────────
    rm -f "${ZIP_PATH}"
    rm -rf "${EXTRACT_DIR}"
    echo ""
done

# ── Final cleanup of temp directory ──────────────────────────────────────────
rm -rf "${TMP_DIR}"
echo "  Cleaned up temporary download files."

# ── Verify ────────────────────────────────────────────────────────────────────
EB_COUNT=$(find "${TARGET_DIR}/Early_Blight" -type f \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.bmp" \) 2>/dev/null | wc -l)
LB_COUNT=$(find "${TARGET_DIR}/Late_Blight" -type f \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.bmp" \) 2>/dev/null | wc -l)
SE_COUNT=$(find "${TARGET_DIR}/Septoria_Leaf_Spot" -type f \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.bmp" \) 2>/dev/null | wc -l)
TOTAL=$((EB_COUNT + LB_COUNT + SE_COUNT))

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  ✓  Cornell Stage4 dataset ready"
echo "     Early_Blight:        ${EB_COUNT} images"
echo "     Late_Blight:         ${LB_COUNT} images"
echo "     Septoria_Leaf_Spot:  ${SE_COUNT} images"
echo "     Total:               ${TOTAL} images"
echo "     Location: ${TARGET_DIR}/"
echo "══════════════════════════════════════════════════════════════"