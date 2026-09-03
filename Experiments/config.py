"""
Central configuration for XAI-Plant experiments.
All paths, hyperparameters, and constants live here.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
EXPERIMENTS_DIR = Path(__file__).parent            # .../XAI-Plant/Experiments/
PROJECT_ROOT    = EXPERIMENTS_DIR.parent           # .../XAI-Plant/
DATASETS_DIR    = PROJECT_ROOT / "Datasets"
TRAIN_DIR       = DATASETS_DIR / "train"
TEST_DIR        = DATASETS_DIR / "test"

OUTPUTS_DIR   = EXPERIMENTS_DIR / "outputs"
CKPT_DIR      = OUTPUTS_DIR / "checkpoints"
ARTIFACT_DIR  = OUTPUTS_DIR / "artifacts"
MLLM_OUT_DIR  = OUTPUTS_DIR / "mllm_reports"
EVAL_OUT_DIR  = OUTPUTS_DIR / "evaluation"

# ── Dataset ────────────────────────────────────────────────────────────────────
# Drop class with only 2 train images and no test images
DROP_CLASSES = {"Tomato_two_spotted_spider_mites_leaf"}
VAL_SPLIT    = 0.15   # fraction of train held out for validation
RANDOM_SEED  = 42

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

# ── Business context per plant species ────────────────────────────────────────
# Approximate crop value (€/hectare) and risk tolerance for XAI report generation
BUSINESS_CONTEXT = {
    "apple":       {"crop_value": 80_000, "risk_aversion": "high"},
    "bell_pepper": {"crop_value": 40_000, "risk_aversion": "medium"},
    "blueberry":   {"crop_value": 60_000, "risk_aversion": "high"},
    "cherry":      {"crop_value": 50_000, "risk_aversion": "medium"},
    "corn":        {"crop_value": 30_000, "risk_aversion": "medium"},
    "grape":       {"crop_value": 70_000, "risk_aversion": "high"},
    "peach":       {"crop_value": 55_000, "risk_aversion": "medium"},
    "potato":      {"crop_value": 35_000, "risk_aversion": "medium"},
    "raspberry":   {"crop_value": 45_000, "risk_aversion": "medium"},
    "soyabean":    {"crop_value": 25_000, "risk_aversion": "low"},
    "squash":      {"crop_value": 20_000, "risk_aversion": "low"},
    "strawberry":  {"crop_value": 65_000, "risk_aversion": "high"},
    "tomato":      {"crop_value": 50_000, "risk_aversion": "high"},
}
