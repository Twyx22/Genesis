"""
GENESIS — evaluation harness. Runs GenesisBench against a model and scores it.

Usage:
  python genesis/evaluation/evaluate.py --model Qwen/Qwen3-1.7B --out reports/BASELINE.json
  python genesis/evaluation/evaluate.py --model runs/genesis-lora/checkpoint-best --out reports/EVALUATION.json
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from benchmarks.genesisbench.bench import BENCH, score_response, CATEGORIES


def load_model(model_path, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, device_map="auto")
    model.eval()
    return tok, model


def render_prompt(tok, user_prompt, system):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user_prompt}]
    # Qwen3 supports disabling thinking; fall back gracefully.
    try:
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text


def generate(tok, model, prompt, system, max_new_tokens=512):
    text = render_prompt(tok, prompt, system)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(gen, skip_special_tokens=True)


SYSTEM_STRUCTURED = (
    "You are GENESIS, a specialized AI model for machine-learning engineering. "
    "You reason from evidence: distinguish hypotheses from observations and proofs. "
    "When asked for structured output, return ONLY valid JSON matching the requested schema. "
    "Never fabricate benchmarks, measurements, or experiments; state when something is a recommendation vs a measured result. "
    "When information is missing, list it explicitly."
)


def run(model_path, out_path, limit=None, verbose=True):
    tok, model = load_model(model_path)
    per_item = {}
    per_cat = {}
    samples = {}
    items = BENCH[:limit] if limit else BENCH
    t0 = time.time()
    for k, it in enumerate(items):
        try:
            resp = generate(tok, model, it["prompt"], SYSTEM_STRUCTURED)
        except Exception as e:
            resp = ""
            per_item[it["id"]] = {"score": 0.0, "error": str(e)}
            if verbose:
                print(f"  {it['id']} ERROR {e}")
            continue
        s, det = score_response(it, resp)
        per_item[it["id"]] = {"score": s, "details": det}
        per_cat.setdefault(it["category"], []).append(s)
        samples[it["id"]] = resp[:600]
        if verbose:
            print(f"  [{k+1}/{len(items)}] {it['id']:<6} {s:.3f}")
    mean = sum(v["score"] for v in per_item.values()) / max(1, len(per_item))
    per_cat_mean = {c: sum(v)/len(v) for c, v in per_cat.items()}
    result = {
        "model": model_path,
        "mean_score": round(mean, 4),
        "per_category": {k: round(v, 4) for k, v in per_cat_mean.items()},
        "per_item": per_item,
        "samples": samples,
        "n_items": len(items),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nMODEL {model_path}  MEAN {result['mean_score']:.4f}  ({len(items)} items, {result['elapsed_sec']}s)")
    for c, v in sorted(per_cat_mean.items()):
        print(f"   {c:<22} {v:.3f}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.model, a.out, a.limit)
