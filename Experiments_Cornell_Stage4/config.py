"""
Central configuration for XAI-Plant Cornell dataset experiments.

3-class disease classification: Early_Blight, Late_Blight, Septoria_Leaf_Spot.

The Cornell Stage4 dataset (DatasetReal/Stage4_copy/) is a larger version
(~40 GB) of the original Stage2 dataset, with the same 3-class structure:
  Early_Blight/        — Early Blight, global plant-level views
  Late_Blight/         — Late Blight, global plant-level views
  Septoria_Leaf_Spot/  — Septoria, global plant-level views

The dataset is downloaded as 3 separate zip files (EB.zip, LB.zip, SE.zip)
from Google Cloud Storage. After extraction and renaming, the images live
in DatasetReal/Stage4_copy/ with descriptive class folder names.

There is no predefined train/test split, so we create a stratified
80/10/10 split (train/val/test) programmatically in dataset.py.

To download and prepare the dataset:
  bash scripts/download_datasets.sh
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
EXPERIMENTS_DIR = Path(__file__).parent                          # .../Experiments_Cornell_Dataset_Stage4/
PROJECT_ROOT    = EXPERIMENTS_DIR.parent                         # .../XAI-Plant-Cornell-Dataset/
DATASET_ROOT    = PROJECT_ROOT / "DatasetReal" / "Stage4_copy"    # raw images live here

# Output directories
OUTPUTS_DIR   = EXPERIMENTS_DIR / "outputs"
CKPT_DIR      = OUTPUTS_DIR / "checkpoints"
ARTIFACT_DIR  = OUTPUTS_DIR / "artifacts"
MLLM_OUT_DIR  = OUTPUTS_DIR / "mllm_reports"
EVAL_OUT_DIR  = OUTPUTS_DIR / "evaluation"

# ── Dataset ────────────────────────────────────────────────────────────────────
# Three disease classes — folder names in DatasetReal/Stage4_copy/
# Using descriptive names consistent with PlantDoc naming conventions.
DISEASE_CLASSES = ["Early_Blight", "Late_Blight", "Septoria_Leaf_Spot"]

# Split ratios for the stratified train/val/test split
# (no predefined split exists in the Cornell dataset)
TRAIN_SPLIT = 0.80
VAL_SPLIT   = 0.10
TEST_SPLIT  = 0.10   # train + val + test must equal 1.0
RANDOM_SEED = 42

# ── EfficientNet-B3 hyperparameters ───────────────────────────────────────────
EFFICIENTNET_CFG = dict(
    model_name    = "efficientnet_b3",
    input_size    = 300,
    batch_size    = 256,           # total across all GPUs
    epochs        = 50,
    lr            = 1e-4,
    lr_min        = 1e-6,
    weight_decay  = 1e-2,
    warmup_epochs = 0,
    focal_gamma   = 2.0,
    # Partial unfreeze: freeze features[0..5], unfreeze features[6..8] + classifier
    unfreeze_from_stage = 6,
)

# ── ConvNeXt-Tiny hyperparameters ─────────────────────────────────────────────
CONVNEXT_CFG = dict(
    model_name    = "convnext_tiny",
    input_size    = 224,
    batch_size    = 256,
    epochs        = 50,
    lr            = 4e-4,
    lr_min        = 1e-6,
    weight_decay  = 0.05,
    warmup_epochs = 5,
    focal_gamma   = 2.0,
    dropout_head  = 0.1,
    # Full fine-tune; stochastic depth is built into torchvision ConvNeXt
)

# ── MLLM configuration ────────────────────────────────────────────────────────
MLLM_CFG = dict(
    gemma_model    = "unsloth/gemma-4-E4B-it",
    qwen_model     = "unsloth/Qwen3.5-4B",
    max_new_tokens = 2048,
    temperature    = 1.0,
    top_p          = 0.95,
    top_k          = 64,
    load_in_4bit   = True,
)

# ── Business context per disease class ──────────────────────────────────────
# Potato/tomato crop context — the three diseases in the Cornell dataset
# are major foliar diseases of potato and tomato.
# Values are approximate €/hectare crop value at risk.
DISEASE_BUSINESS_CONTEXT = {
    "Early_Blight": {
        "disease_name":    "Early Blight",
        "pathogen":        "Alternaria solani",
        "crop_value":      35_000,
        "risk_aversion":   "medium",
        "treatment_urgency": "moderate",
    },
    "Late_Blight": {
        "disease_name":    "Late Blight",
        "pathogen":        "Phytophthora infestans",
        "crop_value":      35_000,
        "risk_aversion":   "high",
        "treatment_urgency": "urgent",
    },
    "Septoria_Leaf_Spot": {
        "disease_name":    "Septoria Leaf Spot",
        "pathogen":        "Septoria lycopersici",
        "crop_value":      50_000,
        "risk_aversion":   "medium",
        "treatment_urgency": "moderate",
    },
}