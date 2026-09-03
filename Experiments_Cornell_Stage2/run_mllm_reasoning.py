#!/usr/bin/env python3
"""
Phase 3 — Multimodal Cognitive Reasoning (Cornell Dataset).

Feeds each test image together with its vision-expert JSON artifact into
Gemma 4 E4B or Qwen3.5 4B (loaded via HuggingFace transformers) to generate:
  • Final diagnosis (arbitrating between the two vision experts)
  • XAI explanation of visible symptoms
  • Business-intelligence recommendation

The Cornell dataset has 3 classes: Early Blight (EB), Late Blight (LB), Septoria (SE).
Prompt is adapted to reflect this domain.

Usage (single GPU, ≥ 40 GB VRAM recommended):
    python run_mllm_reasoning.py --model gemma
    python run_mllm_reasoning.py --model qwen
    python run_mllm_reasoning.py --model gemma --max_samples 20   # quick test
"""

import json
import re
import argparse
from pathlib import Path
from PIL import Image
import torch
from tqdm import tqdm

from config import ARTIFACT_DIR, MLLM_OUT_DIR, MLLM_CFG


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Run MLLM reasoning on Cornell artifacts")
    p.add_argument("--model", required=True, choices=["gemma", "qwen"],
                   help="Which MLLM to use")
    p.add_argument("--max_samples", type=int, default=None,
                   help="Limit number of images (useful for quick testing)")
    return p.parse_args()


# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an expert agricultural AI assistant specialising in plant disease "
    "diagnosis and business-intelligence for crop management. You will receive a "
    "plant image alongside predictions from two independent computer-vision models. "
    "The possible diagnoses are: Early_Blight, Late_Blight, or Septoria_Leaf_Spot. "
    "Your role is to synthesise these predictions, resolve any disagreement using "
    "visual evidence, and deliver a precise, actionable business recommendation."
)

SYSTEM_PROMPT_QWEN = (
    "You are a plant disease diagnosis assistant for potato/tomato foliar diseases. "
    "The possible diagnoses are: Early_Blight, Late_Blight, or Septoria_Leaf_Spot. "
    "You must respond with ONLY a JSON object. "
    "No thinking. No explanation. No markdown. Just the JSON."
)

def build_user_prompt(artifact: dict) -> str:
    experts = artifact["vision_experts"]
    ctx     = artifact["business_context"]

    def fmt(preds):
        if not preds:
            return "  (no predictions available)"
        return "\n".join(
            f"  {i+1}. {p['class']}  (confidence: {p['confidence']:.1%})"
            for i, p in enumerate(preds)
        )

    disease_name = ctx.get("disease_name", "Unknown")
    pathogen     = ctx.get("pathogen", "Unknown")

    return f"""Below is a plant image captured in the field (Cornell dataset).
Two specialised computer-vision models have independently analysed it.
The three possible disease classes are:
  - Early_Blight       (Alternaria solani)
  - Late_Blight        (Phytophthora infestans)
  - Septoria_Leaf_Spot (Septoria lycopersici)

--- EfficientNet-B3 (compound-scaled CNN) ---
{fmt(experts.get('EfficientNet-B3', []))}

--- ConvNeXt-Tiny (modernised ConvNet) ---
{fmt(experts.get('ConvNeXt-Tiny', []))}

--- Business Context ---
  Predicted disease              : {disease_name}
  Pathogen                       : {pathogen}
  Estimated crop value at risk   : €{ctx.get('crop_value', 35000):,}
  Current weather conditions     : {ctx.get('current_weather', 'unknown')}
  Risk-aversion level            : {ctx.get('risk_aversion', 'medium')}
  Treatment urgency baseline     : {ctx.get('treatment_urgency', 'moderate')}

IMPORTANT: You must respond with ONLY a valid JSON object. No reasoning, no explanation, no markdown code blocks — just the JSON.

The JSON must be exactly in this format:
{{
  "final_diagnosis": "<one of: Early_Blight, Late_Blight, Septoria_Leaf_Spot>",
  "confidence": "<Low|Medium|High>",
  "arbitration_reasoning": "<how you resolved any disagreement between the models>",
  "visual_symptoms_observed": "<specific visual evidence supporting the diagnosis>",
  "risk_level": "<Low|Medium|High|Critical>",
  "business_recommendation": "<actionable intervention with urgency and estimated financial impact>",
  "treatment_window_hours": <integer, or null if not applicable>
}}"""


# ── Model loaders ─────────────────────────────────────────────────────────────

def load_gemma(cfg: dict):
    """Load Gemma 4 E4B via transformers."""
    from transformers import AutoProcessor, AutoModelForImageTextToText
    model_id = cfg["gemma_model"]
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype="auto",
        device_map="auto",
    )
    model.eval()
    return model, processor


def load_qwen(cfg: dict):
    """Load Qwen3.5 4B VL via transformers."""
    from transformers import AutoProcessor, AutoModelForImageTextToText
    model_id = cfg["qwen_model"]
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype="auto",
        device_map="auto",
    )
    model.eval()
    return model, processor


# ── Inference wrappers ────────────────────────────────────────────────────────

def _generate_gemma(model, processor, messages: list, cfg: dict) -> str:
    """Generate response for Gemma models."""
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt = True,
        tokenize              = True,
        return_dict           = True,
        return_tensors        = "pt",
    )
    inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()}

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens = cfg["max_new_tokens"],
            temperature    = cfg["temperature"],
            use_cache      = True,
            do_sample      = True,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    return processor.decode(out_ids[0][prompt_len:], skip_special_tokens=True)


def _generate_qwen(model, processor, messages: list, cfg: dict) -> str:
    """Generate response for Qwen models with thinking mode disabled."""
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt = True,
        tokenize              = True,
        return_dict           = True,
        return_tensors        = "pt",
        enable_thinking       = False,   # suppress chain-of-thought reasoning
    )
    inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()}

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens = cfg["max_new_tokens"],
            temperature    = cfg["temperature"],
            use_cache      = True,
            do_sample      = True,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    return processor.decode(out_ids[0][prompt_len:], skip_special_tokens=True)


def run_inference(model_key: str, model, processor, image: Image.Image,
                  artifact: dict, cfg: dict) -> str:
    user_text = build_user_prompt(artifact)

    if model_key == "gemma":
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": user_text},
                ],
            },
        ]
        return _generate_gemma(model, processor, messages, cfg)
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_QWEN},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": user_text},
                ],
            },
        ]
        return _generate_qwen(model, processor, messages, cfg)


# ── Response parser ───────────────────────────────────────────────────────────

# Maps full disease names, common variants, and old codes back to the
# canonical class folder names so that MLLM outputs are normalised.
DIASEASE_NAME_TO_CODE = {
    # Canonical folder names (pass-through)
    "early_blight":          "Early_Blight",
    "late_blight":           "Late_Blight",
    "septoria_leaf_spot":    "Septoria_Leaf_Spot",
    # Common variants the MLLM might return
    "early blight":         "Early_Blight",
    "late blight":          "Late_Blight",
    "septoria":              "Septoria_Leaf_Spot",
    "septoria leaf spot":   "Septoria_Leaf_Spot",
    # Old short codes (in case MLLM returns them)
    "eb":                   "Early_Blight",
    "lb":                    "Late_Blight",
    "se":                    "Septoria_Leaf_Spot",
}


def _normalize_diagnosis(value: str) -> str:
    """Normalise an MLLM final_diagnosis to a class code (EB/LB/SE)."""
    if not value:
        return value
    key = value.strip().lower()
    return DIASEASE_NAME_TO_CODE.get(key, value.strip())


def parse_json_response(raw: str, artifact: dict | None = None) -> dict:
    """Extract a JSON object from the model output.
    Tries raw JSON first, then strips markdown code fences and retries.
    Returns a parse_error dict only if both attempts fail.
    """
    # Try 1: raw JSON
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if "final_diagnosis" in parsed:
                parsed["final_diagnosis"] = _normalize_diagnosis(parsed["final_diagnosis"])
            return parsed
        except json.JSONDecodeError:
            pass

    # Try 2: strip markdown code fences
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "")
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if "final_diagnosis" in parsed:
                parsed["final_diagnosis"] = _normalize_diagnosis(parsed["final_diagnosis"])
            return parsed
        except json.JSONDecodeError:
            pass

    return {"raw_response": raw, "parse_error": True}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg  = MLLM_CFG

    out_dir = MLLM_OUT_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load artifacts
    agg_path = ARTIFACT_DIR / "_all_artifacts.json"
    assert agg_path.exists(), (
        "Aggregated artifacts not found. Run generate_artifacts.py first."
    )
    artifacts  = json.load(open(agg_path))
    image_ids  = list(artifacts.keys())
    if args.max_samples:
        image_ids = image_ids[: args.max_samples]

    print(f"\nProcessing {len(image_ids)} images with {args.model.upper()} …")

    # Load MLLM
    print(f"Loading model ({args.model}) …")
    if args.model == "gemma":
        model_id = cfg["gemma_model"]
        model, processor = load_gemma(cfg)
    else:
        model_id = cfg["qwen_model"]
        model, processor = load_qwen(cfg)
    print(f"  Loaded: {model_id}\n")

    results = {}
    errors  = 0

    for image_id in tqdm(image_ids, desc=f"{args.model} reasoning"):
        artifact = artifacts[image_id]
        img_path = artifact["image_path"]

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as exc:
            tqdm.write(f"  [WARN] Cannot open {img_path}: {exc}")
            errors += 1
            continue

        raw_response = run_inference(args.model, model, processor, image, artifact, cfg)
        parsed       = parse_json_response(raw_response, artifact)

        result = {
            "image_id":       image_id,
            "ground_truth":   artifact.get("ground_truth", ""),
            "model_id":       model_id,
            "vision_experts": artifact["vision_experts"],
            "mllm_analysis":  parsed,
            "raw_response":   raw_response,
        }
        results[image_id] = result

        # Per-image output file
        (out_dir / (Path(image_id).stem + ".json")).write_text(
            json.dumps(result, indent=2)
        )

    # Aggregated output
    agg_out = out_dir / "_all_results.json"
    agg_out.write_text(json.dumps(results, indent=2))

    print(f"\n✓  {len(results)} reports saved to {out_dir}")
    if errors:
        print(f"   ({errors} images skipped due to errors)")
    print(f"   Aggregated → {agg_out}")


if __name__ == "__main__":
    main()