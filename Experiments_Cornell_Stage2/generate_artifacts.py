#!/usr/bin/env python3
"""
Run inference with both fine-tuned vision models on the Cornell test set
and save structured JSON prediction artifacts — one file per image plus an
aggregated file used by the MLLM reasoning stage.

Usage (single GPU):
    python generate_artifacts.py
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.models as models

from config import (
    CKPT_DIR, ARTIFACT_DIR, DISEASE_BUSINESS_CONTEXT,
)
from dataset import build_datasets, get_transforms, CornellDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K  = 3   # top-K predictions to store per model


# ── Model loader ──────────────────────────────────────────────────────────────

def load_trained_model(model_name: str, classes: list) -> nn.Module:
    """Rebuild the model architecture and load fine-tuned weights."""
    num_classes = len(classes)
    ckpt_path   = CKPT_DIR / model_name / "best.pth"
    assert ckpt_path.exists(), (
        f"Checkpoint not found: {ckpt_path}\n"
        f"Run train.py --model {model_name} first."
    )
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)

    if model_name == "efficientnet_b3":
        model = models.efficientnet_b3(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes),
        )
    elif model_name == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier = nn.Sequential(
            model.classifier[0],
            model.classifier[1],
            nn.Dropout(p=0.1),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.load_state_dict(ckpt["model"])
    model.eval().to(DEVICE)
    return model


# ── Inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader, classes: list) -> dict:
    """
    Returns {filename: [{"class": str, "confidence": float}, ...]} for top-K.
    """
    results = {}
    for imgs, _, filenames in tqdm(loader, desc="  inference", leave=False):
        imgs      = imgs.to(DEVICE, non_blocking=True)
        probs     = F.softmax(model(imgs), dim=-1)
        vals, idx = probs.topk(TOP_K, dim=-1)
        for i, fname in enumerate(filenames):
            results[fname] = [
                {
                    "class":      classes[idx[i][k].item()],
                    "confidence": round(vals[i][k].item(), 4),
                }
                for k in range(TOP_K)
            ]
    return results


# ── Business-context helper ───────────────────────────────────────────────────

def resolve_business_context(class_name: str) -> dict:
    """Map a predicted class code to its business context dict."""
    ctx = DISEASE_BUSINESS_CONTEXT.get(class_name, {})
    return {
        "disease_name":      ctx.get("disease_name", class_name),
        "pathogen":          ctx.get("pathogen", "Unknown"),
        "crop_value":        ctx.get("crop_value", 35_000),
        "current_weather":   "variable",   # placeholder; plug in a weather API
        "risk_aversion":     ctx.get("risk_aversion", "medium"),
        "treatment_urgency": ctx.get("treatment_urgency", "moderate"),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Load class list from the EfficientNet checkpoint (canonical class order)
    classes_path = CKPT_DIR / "efficientnet_b3" / "classes.json"
    assert classes_path.exists(), (
        "classes.json not found. Train EfficientNet-B3 first."
    )
    classes     = json.load(open(classes_path))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    num_classes  = len(classes)

    # ── Build the test set (same stratified split as training) ──────────────
    print(f"\nBuilding datasets to extract the test split …")
    _, _, test_ds, _, _ = build_datasets("efficientnet_b3")
    test_samples = test_ds.samples   # [(path, label_idx), ...]
    print(f"Test samples: {len(test_samples)}  |  Classes: {num_classes} ({classes})")

    # ── Load models ──────────────────────────────────────────────────────────
    print("\nLoading EfficientNet-B3 …")
    eff_model = load_trained_model("efficientnet_b3", classes)
    print("Loading ConvNeXt-Tiny …")
    cnx_model = load_trained_model("convnext_tiny",   classes)

    # ── DataLoaders (one per model — different input sizes) ──────────────────
    eff_ds = CornellDataset(test_samples, get_transforms("efficientnet_b3", is_train=False))
    cnx_ds = CornellDataset(test_samples, get_transforms("convnext_tiny",   is_train=False))

    eff_loader = DataLoader(eff_ds, batch_size=64, num_workers=4, pin_memory=True)
    cnx_loader = DataLoader(cnx_ds, batch_size=64, num_workers=4, pin_memory=True)

    # ── Inference ────────────────────────────────────────────────────────────
    print("\nRunning EfficientNet-B3 inference …")
    eff_preds = run_inference(eff_model, eff_loader, classes)

    print("Running ConvNeXt-Tiny inference …")
    cnx_preds = run_inference(cnx_model, cnx_loader, classes)

    # ── Build artifacts ──────────────────────────────────────────────────────
    artifacts = {}
    for img_path, true_label in test_samples:
        fname     = Path(img_path).name
        top_class = eff_preds.get(fname, [{}])[0].get("class", "")

        artifact = {
            "image_id":      fname,
            "image_path":    str(img_path),
            "ground_truth":  classes[true_label],
            "vision_experts": {
                "EfficientNet-B3": eff_preds.get(fname, []),
                "ConvNeXt-Tiny":   cnx_preds.get(fname, []),
            },
            "business_context": resolve_business_context(top_class),
        }
        artifacts[fname] = artifact

        # Individual artifact JSON (consumed by MLLM reasoning script)
        (ARTIFACT_DIR / (Path(fname).stem + ".json")).write_text(
            json.dumps(artifact, indent=2)
        )

    # Aggregated file consumed by evaluate.py
    agg_path = ARTIFACT_DIR / "_all_artifacts.json"
    agg_path.write_text(json.dumps(artifacts, indent=2))

    print(f"\n✓  {len(artifacts)} artifacts saved to {ARTIFACT_DIR}")
    print(f"   Aggregated → {agg_path}")


if __name__ == "__main__":
    main()