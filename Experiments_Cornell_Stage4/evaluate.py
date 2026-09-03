#!/usr/bin/env python3
"""
Evaluation — computes and prints accuracy / F1 for:
  1. EfficientNet-B3 (top-1)
  2. ConvNeXt-Tiny   (top-1)
  3. Gemma 4 E4B     MLLM final_diagnosis  (if available)
  4. Qwen3.5 4B      MLLM final_diagnosis  (if available)

Saves a metrics summary JSON and a confusion matrix PNG for the vision models.

Usage:
    python evaluate.py
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from config import ARTIFACT_DIR, MLLM_OUT_DIR, EVAL_OUT_DIR


# ── Helpers ───────────────────────────────────────────────────────────────────

def compute_and_print(name: str, y_true: list, y_pred: list, labels: list) -> dict | None:
    """Filter to valid predictions, compute metrics, print summary."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if p in labels]
    if not pairs:
        print(f"\n  [{name}]  No valid predictions found — skipping.\n")
        return None

    yt, yp = zip(*pairs)
    acc        = accuracy_score(yt, yp)
    f1_macro   = f1_score(yt, yp, average="macro",    zero_division=0, labels=labels)
    f1_weighted = f1_score(yt, yp, average="weighted", zero_division=0, labels=labels)
    coverage   = len(yt) / len(y_true)

    print(f"\n{'─'*65}")
    print(f"  {name}")
    print(f"{'─'*65}")
    print(f"  Top-1 Accuracy   : {acc:.4f}  ({acc*100:.1f} %)")
    print(f"  Macro   F1-Score : {f1_macro:.4f}")
    print(f"  Weighted F1-Score: {f1_weighted:.4f}")
    print(f"  Coverage         : {len(yt)}/{len(y_true)}  ({coverage*100:.1f} %)")

    return {
        "accuracy":          round(acc,         4),
        "macro_f1":          round(f1_macro,    4),
        "weighted_f1":       round(f1_weighted, 4),
        "valid_samples":     len(yt),
        "total_samples":     len(y_true),
        "coverage":          round(coverage,    4),
    }


def save_confusion_matrix(y_true, y_pred, labels, title: str, out_path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm, xticklabels=labels, yticklabels=labels,
        annot=True, fmt="d", cmap="Blues", ax=ax,
        annot_kws={"size": 14},
    )
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Ground Truth", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=11)
    plt.yticks(rotation=0, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load artifacts ───────────────────────────────────────────────────────
    agg_path = ARTIFACT_DIR / "_all_artifacts.json"
    assert agg_path.exists(), "Run generate_artifacts.py first."
    artifacts  = json.load(open(agg_path))

    image_ids = list(artifacts.keys())
    y_true    = [artifacts[i]["ground_truth"] for i in image_ids]
    labels    = sorted(set(y_true))

    # ── Vision model top-1 predictions ───────────────────────────────────────
    y_eff = [
        artifacts[i]["vision_experts"]["EfficientNet-B3"][0]["class"]
        if artifacts[i]["vision_experts"].get("EfficientNet-B3") else ""
        for i in image_ids
    ]
    y_cnx = [
        artifacts[i]["vision_experts"]["ConvNeXt-Tiny"][0]["class"]
        if artifacts[i]["vision_experts"].get("ConvNeXt-Tiny") else ""
        for i in image_ids
    ]

    # ── MLLM final_diagnosis ─────────────────────────────────────────────────
    def load_mllm_preds(model_key: str) -> list:
        path = MLLM_OUT_DIR / model_key / "_all_results.json"
        if not path.exists():
            return [""] * len(image_ids)
        data = json.load(open(path))
        return [
            data.get(i, {}).get("mllm_analysis", {}).get("final_diagnosis", "")
            for i in image_ids
        ]

    y_gemma = load_mllm_preds("gemma")
    y_qwen  = load_mllm_preds("qwen")

    # ── Metrics ──────────────────────────────────────────────────────────────
    print("\n" + "═"*65)
    print("  XAI-Plant Cornell Dataset — Evaluation Results")
    print("  3-class: Early Blight (EB), Late Blight (LB), Septoria (SE)")
    print("═"*65)

    summary = {}
    summary["EfficientNet-B3"]       = compute_and_print("EfficientNet-B3",    y_true, y_eff,   labels)
    summary["ConvNeXt-Tiny"]         = compute_and_print("ConvNeXt-Tiny",      y_true, y_cnx,   labels)
    if any(y_gemma):
        summary["Gemma 4 E4B (MLLM)"] = compute_and_print("Gemma 4 E4B (MLLM)", y_true, y_gemma, labels)
    if any(y_qwen):
        summary["Qwen3.5 4B (MLLM)"]  = compute_and_print("Qwen3.5 4B (MLLM)",  y_true, y_qwen,  labels)

    # ── Classification report for vision models ───────────────────────────────
    for name, y_pred in [("EfficientNet-B3", y_eff), ("ConvNeXt-Tiny", y_cnx)]:
        pairs = [(t, p) for t, p in zip(y_true, y_pred) if p in labels]
        if pairs:
            yt, yp = zip(*pairs)
            report_path = EVAL_OUT_DIR / f"classification_report_{name.lower().replace('-','_')}.txt"
            report_path.write_text(
                classification_report(yt, yp, labels=labels, zero_division=0)
            )
            print(f"\n  Full classification report → {report_path}")

    # ── Confusion matrices ────────────────────────────────────────────────────
    print("\nSaving confusion matrices …")
    for name, y_pred in [("EfficientNet-B3", y_eff), ("ConvNeXt-Tiny", y_cnx)]:
        pairs = [(t, p) for t, p in zip(y_true, y_pred) if p in labels]
        if pairs:
            yt, yp = zip(*pairs)
            save_confusion_matrix(
                yt, yp, labels,
                title    = f"{name} — Confusion Matrix (Cornell Test Set)",
                out_path = EVAL_OUT_DIR / f"confusion_matrix_{name.lower().replace('-','_')}.png",
            )

    # ── MLLM risk-level distribution ─────────────────────────────────────────
    for model_key, display in [("gemma", "Gemma 4 E4B"), ("qwen", "Qwen3.5 4B")]:
        path = MLLM_OUT_DIR / model_key / "_all_results.json"
        if not path.exists():
            continue
        data = json.load(open(path))
        risk_counts = {}
        for v in data.values():
            rl = v.get("mllm_analysis", {}).get("risk_level", "Unknown")
            risk_counts[rl] = risk_counts.get(rl, 0) + 1
        summary.setdefault(f"{display} (MLLM)", {})["risk_distribution"] = risk_counts
        print(f"\n  {display} risk-level distribution: {risk_counts}")

    # ── Save summary JSON ─────────────────────────────────────────────────────
    out_json = EVAL_OUT_DIR / "metrics_summary.json"
    out_json.write_text(json.dumps({k: v for k, v in summary.items() if v}, indent=2))
    print(f"\n✓  Metrics summary saved → {out_json}\n")


if __name__ == "__main__":
    main()