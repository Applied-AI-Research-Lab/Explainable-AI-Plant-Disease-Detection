#!/usr/bin/env python3
"""
Deep analysis of the XAI-Plant Cornell experimental results for paper insights.

Computes:
  1. Vision model agreement / disagreement rate
  2. MLLM override behaviour (agrees with EfficientNet, ConvNeXt, or neither)
  3. Accuracy in each conflict scenario
  4. When arbitration helps vs. hurts
  5. Confidence analysis (high-conflict vs. low-conflict images)
  6. Per-class breakdown of arbitration benefit
  7. Business risk distribution comparison

Run from Experiments_Cornell_Dataset_Stage4/:
    python analysis.py
"""

import json
from pathlib import Path
from collections import defaultdict

# ── Paths ────────────────────────────────────────────────────────────────────
ARTIFACT_PATH  = Path("outputs/artifacts/_all_artifacts.json")
GEMMA_PATH     = Path("outputs/mllm_reports/gemma/_all_results.json")
QWEN_PATH      = Path("outputs/mllm_reports/qwen/_all_results.json")


def load_json_safe(path: Path) -> dict:
    """Load JSON or return empty dict if file doesn't exist."""
    if not path.exists():
        print(f"  [WARN] {path} not found — MLLM analysis will be limited.")
        return {}
    return json.load(open(path))


# ── Load data ─────────────────────────────────────────────────────────────────
artifacts = load_json_safe(ARTIFACT_PATH)
gemma_all = load_json_safe(GEMMA_PATH)
qwen_all  = load_json_safe(QWEN_PATH)


def top1(experts, model):
    preds = experts.get(model, [])
    return preds[0]["class"] if preds else None

def top1_conf(experts, model):
    preds = experts.get(model, [])
    return preds[0]["confidence"] if preds else 0.0

def is_correct(pred, gt):
    if not pred or not gt:
        return None
    return pred.lower().strip() == gt.lower().strip()


# ── Build per-image record ────────────────────────────────────────────────────
records = []
for img_id, art in artifacts.items():
    gt      = art.get("ground_truth", "")
    experts = art.get("vision_experts", {})

    eff_pred = top1(experts, "EfficientNet-B3")
    cnx_pred = top1(experts, "ConvNeXt-Tiny")
    eff_conf = top1_conf(experts, "EfficientNet-B3")
    cnx_conf = top1_conf(experts, "ConvNeXt-Tiny")

    gem_ana  = gemma_all.get(img_id, {}).get("mllm_analysis", {})
    qwn_ana  = qwen_all.get(img_id, {}).get("mllm_analysis", {})
    gem_pred = gem_ana.get("final_diagnosis") if not gem_ana.get("parse_error") else None
    qwn_pred = qwn_ana.get("final_diagnosis") if not qwn_ana.get("parse_error") else None
    gem_risk = gem_ana.get("risk_level", "Unknown")
    qwn_risk = qwn_ana.get("risk_level", "Unknown")

    # Agreement between vision models
    vision_agree = (eff_pred == cnx_pred) if (eff_pred and cnx_pred) else None

    # MLLM override classification (per MLLM)
    def override_type(mllm_pred):
        if not mllm_pred:
            return "no_prediction"
        if mllm_pred == eff_pred and mllm_pred == cnx_pred:
            return "agrees_both"
        elif mllm_pred == eff_pred:
            return "agrees_efficientnet"
        elif mllm_pred == cnx_pred:
            return "agrees_convnext"
        else:
            return "overrides_both"

    records.append({
        "img_id":       img_id,
        "gt":           gt,
        "eff_pred":     eff_pred,
        "cnx_pred":     cnx_pred,
        "eff_conf":     eff_conf,
        "cnx_conf":     cnx_conf,
        "gem_pred":     gem_pred,
        "qwn_pred":     qwn_pred,
        "gem_risk":     gem_risk,
        "qwn_risk":     qwn_risk,
        "vision_agree": vision_agree,
        "eff_correct":  is_correct(eff_pred, gt),
        "cnx_correct":  is_correct(cnx_pred, gt),
        "gem_correct":  is_correct(gem_pred, gt),
        "qwn_correct":  is_correct(qwn_pred, gt),
        "gem_override": override_type(gem_pred),
        "qwn_override": override_type(qwn_pred),
        "max_conf":     max(eff_conf, cnx_conf),
        "conf_gap":     abs(eff_conf - cnx_conf),
    })


def pct(n, d):
    return f"{n/d*100:.1f}%" if d else "N/A"

def acc(recs, pred_key):
    valid = [r for r in recs if r[pred_key] is not None]
    correct = sum(1 for r in valid if r[pred_key])
    return correct, len(valid)


print("=" * 70)
print("  XAI-Plant Cornell Dataset — Deep Analysis for Paper")
print("  3-class: EB / LB / SE")
print("=" * 70)
total = len(records)
print(f"\nTotal test images: {total}\n")


# ── 1. Vision model agreement ─────────────────────────────────────────────────
agree    = [r for r in records if r["vision_agree"] is True]
disagree = [r for r in records if r["vision_agree"] is False]
print(f"{'─'*70}")
print(f"1. VISION MODEL AGREEMENT  (EfficientNet-B3 vs ConvNeXt-Tiny)")
print(f"{'─'*70}")
print(f"  Agree    : {len(agree):>4}  ({pct(len(agree), total)})")
print(f"  Disagree : {len(disagree):>4}  ({pct(len(disagree), total)})")

# Accuracy when they agree vs. disagree
eff_agree_c, eff_agree_n  = acc(agree, "eff_correct")
cnx_agree_c, cnx_agree_n  = acc(agree, "cnx_correct")
gem_agree_c, gem_agree_n  = acc(agree, "gem_correct")
qwn_agree_c, qwn_agree_n  = acc(agree, "qwn_correct")

eff_dis_c, eff_dis_n  = acc(disagree, "eff_correct")
cnx_dis_c, cnx_dis_n  = acc(disagree, "cnx_correct")
gem_dis_c, gem_dis_n  = acc(disagree, "gem_correct")
qwn_dis_c, qwn_dis_n  = acc(disagree, "qwn_correct")

print(f"\n  When vision models AGREE ({len(agree)} images):")
print(f"    EfficientNet-B3 : {pct(eff_agree_c, eff_agree_n)}")
print(f"    ConvNeXt-Tiny   : {pct(cnx_agree_c, cnx_agree_n)}")
print(f"    Gemma 4 E4B     : {pct(gem_agree_c, gem_agree_n)}")
print(f"    Qwen3.5 4B      : {pct(qwn_agree_c, qwn_agree_n)}")

print(f"\n  When vision models DISAGREE ({len(disagree)} images):")
print(f"    EfficientNet-B3 : {pct(eff_dis_c, eff_dis_n)}")
print(f"    ConvNeXt-Tiny   : {pct(cnx_dis_c, cnx_dis_n)}")
print(f"    Gemma 4 E4B     : {pct(gem_dis_c, gem_dis_n)}")
print(f"    Qwen3.5 4B      : {pct(qwn_dis_c, qwn_dis_n)}")


# ── 2. MLLM override behaviour ────────────────────────────────────────────────
print(f"\n{'─'*70}")
print(f"2. MLLM OVERRIDE BEHAVIOUR")
print(f"{'─'*70}")
for mllm_name, override_key, correct_key in [
    ("Gemma 4 E4B", "gem_override", "gem_correct"),
    ("Qwen3.5 4B",  "qwn_override", "qwn_correct"),
]:
    print(f"\n  {mllm_name}:")
    for otype in ["agrees_both", "agrees_convnext", "agrees_efficientnet", "overrides_both"]:
        group = [r for r in records if r[override_key] == otype]
        c, n  = acc(group, correct_key)
        print(f"    {otype:<28}: {len(group):>4} cases  →  accuracy {pct(c, n)}")


# ── 3. Arbitration benefit / hurt ─────────────────────────────────────────────
print(f"\n{'─'*70}")
print(f"3. ARBITRATION BENEFIT  (Gemma vs. best vision model per image)")
print(f"{'─'*70}")
gem_helps = gem_hurts = gem_neutral = gem_na = 0
for r in records:
    if r["gem_correct"] is None:
        gem_na += 1
        continue
    best_vision = r["cnx_correct"] or r["eff_correct"]  # True if either is correct
    if r["gem_correct"] and not best_vision:
        gem_helps += 1
    elif not r["gem_correct"] and best_vision:
        gem_hurts += 1
    else:
        gem_neutral += 1

valid_gem = total - gem_na
print(f"  Gemma improves over best vision model : {gem_helps:>4}  ({pct(gem_helps, valid_gem)})")
print(f"  Gemma hurts  vs. best vision model    : {gem_hurts:>4}  ({pct(gem_hurts, valid_gem)})")
print(f"  Neutral (same outcome)                : {gem_neutral:>4}  ({pct(gem_neutral, valid_gem)})")
print(f"  No Gemma prediction                   : {gem_na:>4}")

qwn_helps = qwn_hurts = qwn_neutral = qwn_na = 0
for r in records:
    if r["qwn_correct"] is None:
        qwn_na += 1
        continue
    best_vision = r["cnx_correct"] or r["eff_correct"]
    if r["qwn_correct"] and not best_vision:
        qwn_helps += 1
    elif not r["qwn_correct"] and best_vision:
        qwn_hurts += 1
    else:
        qwn_neutral += 1

valid_qwn = total - qwn_na
print(f"\n  Qwen  improves over best vision model  : {qwn_helps:>4}  ({pct(qwn_helps, valid_qwn)})")
print(f"  Qwen  hurts  vs. best vision model     : {qwn_hurts:>4}  ({pct(qwn_hurts, valid_qwn)})")
print(f"  Neutral (same outcome)                 : {qwn_neutral:>4}  ({pct(qwn_neutral, valid_qwn)})")
print(f"  No Qwen prediction                     : {qwn_na:>4}")


# ── 4. Vision-both-wrong, MLLM-correct ("rescue" cases) ─────────────────────
print(f"\n{'─'*70}")
print(f"4. RESCUE CASES  (both vision models wrong, MLLM correct)")
print(f"{'─'*70}")
both_wrong = [r for r in records
              if r["eff_correct"] is False and r["cnx_correct"] is False]
gem_rescues = [r for r in both_wrong if r["gem_correct"] is True]
qwn_rescues = [r for r in both_wrong if r["qwn_correct"] is True]
print(f"  Both vision models wrong : {len(both_wrong):>4} images  ({pct(len(both_wrong), total)})")
print(f"  Gemma rescues            : {len(gem_rescues):>4}  ({pct(len(gem_rescues), len(both_wrong))})")
print(f"  Qwen  rescues            : {len(qwn_rescues):>4}  ({pct(len(qwn_rescues), len(both_wrong))})")


# ── 5. Vision-both-correct, MLLM-wrong ("damage" cases) ─────────────────────
print(f"\n{'─'*70}")
print(f"5. DAMAGE CASES  (both vision models correct, MLLM wrong)")
print(f"{'─'*70}")
both_correct = [r for r in records
                if r["eff_correct"] is True and r["cnx_correct"] is True]
gem_damages  = [r for r in both_correct if r["gem_correct"] is False]
qwn_damages  = [r for r in both_correct if r["qwn_correct"] is False]
print(f"  Both vision models correct : {len(both_correct):>4} images  ({pct(len(both_correct), total)})")
print(f"  Gemma wrong (damage)       : {len(gem_damages):>4}  ({pct(len(gem_damages), len(both_correct))})")
print(f"  Qwen  wrong (damage)       : {len(qwn_damages):>4}  ({pct(len(qwn_damages), len(both_correct))})")


# ── 6. Confidence analysis ────────────────────────────────────────────────────
print(f"\n{'─'*70}")
print(f"6. CONFIDENCE ANALYSIS")
print(f"{'─'*70}")

def conf_bucket(r):
    m = r["max_conf"]
    if m >= 0.8:   return "high (>=0.8)"
    if m >= 0.5:   return "medium (0.5-0.8)"
    return              "low (<0.5)"

buckets = ["high (>=0.8)", "medium (0.5-0.8)", "low (<0.5)"]
for b in buckets:
    grp = [r for r in records if conf_bucket(r) == b]
    eff_c, eff_n = acc(grp, "eff_correct")
    cnx_c, cnx_n = acc(grp, "cnx_correct")
    gem_c, gem_n = acc(grp, "gem_correct")
    print(f"  {b}  ({len(grp)} images):")
    print(f"    EfficientNet-B3: {pct(eff_c, eff_n)}  ConvNeXt-Tiny: {pct(cnx_c, cnx_n)}  Gemma: {pct(gem_c, gem_n)}")


# ── 7. Per-class MLLM gain ────────────────────────────────────────────────────
print(f"\n{'─'*70}")
print(f"7. PER-CLASS MLLM GAIN  (Gemma accuracy vs ConvNeXt-Tiny accuracy)")
print(f"{'─'*70}")
classes = sorted(set(r["gt"] for r in records if r["gt"]))
gains = []
for cls in classes:
    grp = [r for r in records if r["gt"] == cls]
    cnx_c, cnx_n = acc(grp, "cnx_correct")
    gem_c, gem_n = acc(grp, "gem_correct")
    if cnx_n and gem_n:
        delta = (gem_c / gem_n) - (cnx_c / cnx_n)
        gains.append((cls, cnx_c/cnx_n, gem_c/gem_n, delta, len(grp)))

gains.sort(key=lambda x: -x[3])
print(f"  {'Class':<10} {'CNX':>8} {'GEM':>8} {'Delta':>8}  {'N':>5}")
print(f"  {'─'*10} {'─'*8} {'─'*8} {'─'*8}  {'─'*5}")
for cls, cnx_acc, gem_acc, delta, n in gains:
    sign = "+" if delta >= 0 else ""
    print(f"  {cls:<10} {cnx_acc*100:>7.0f}%  {gem_acc*100:>7.0f}%  {sign}{delta*100:>6.1f}%  {n:>5}")


# ── 8. Risk distribution ──────────────────────────────────────────────────────
print(f"\n{'─'*70}")
print(f"8. BUSINESS RISK DISTRIBUTION")
print(f"{'─'*70}")
for mllm_name, risk_key in [("Gemma 4 E4B", "gem_risk"), ("Qwen3.5 4B", "qwn_risk")]:
    counts = defaultdict(int)
    for r in records:
        counts[r[risk_key]] += 1
    print(f"  {mllm_name}: ", end="")
    print("  ".join(f"{k}: {v}" for k, v in sorted(counts.items())))

print(f"\n{'='*70}")
print("  Analysis complete.")
print(f"{'='*70}\n")