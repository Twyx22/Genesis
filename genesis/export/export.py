"""
GENESIS — export: merge trained LoRA adapters into a standalone model.

Loads the base model + adapter, folds the adapter into the base weights, saves a
complete safetensors artifact (weights + tokenizer + config + generation config),
and runs a load + inference smoke test to verify the export.

Usage:
  python genesis/export/export.py --base Qwen/Qwen3-1.7B --adapter runs/genesis-lora \
      --out release/Genesis-1.7B
"""
from __future__ import annotations
import os, sys, json, argparse
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def build(base, adapter, out):
    print(f"[export] base={base} adapter={adapter} -> {out}")
    tok = AutoTokenizer.from_pretrained(adapter if os.path.isdir(adapter) else base)

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, adapter)
    model = model.merge_and_unload()
    model.eval()

    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    print(f"[export] saved merged model to {out}")

    # write a generation config
    try:
        gen = model.generation_config
        gen.do_sample = True
        gen.temperature = 0.6
        gen.top_p = 0.95
        gen.top_k = 20
        gen.max_new_tokens = 1024
        gen.save_pretrained(out)
    except Exception as e:
        print("[export] gen config:", e)

    # ---- smoke test: reload from disk and generate ----
    print("[export] reloading from disk for verification...")
    tok2 = AutoTokenizer.from_pretrained(out)
    m2 = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16, device_map="auto")
    m2.eval()
    msgs = [{"role": "system", "content": "You are GENESIS, a specialized AI model for machine-learning engineering."},
            {"role": "user", "content": "My training loss decreases while validation loss increases. What is the likely cause? Answer in one sentence."}]
    try:
        text = tok2.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok2.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok2(text, return_tensors="pt").to(m2.device)
    with torch.no_grad():
        out_ids = m2.generate(**inputs, max_new_tokens=80, do_sample=False,
                              pad_token_id=tok2.eos_token_id)
    resp = tok2.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print("[export] sample generation:", resp[:300])
    with open(os.path.join(out, "export_smoke.json"), "w") as f:
        json.dump({"sample_generation": resp[:500]}, f, indent=2)

    # weight-change / integrity stats
    n_params = sum(p.numel() for p in m2.parameters())
    total_bytes = 0
    for _, _, files in os.walk(out):
        for fn in files:
            total_bytes += os.path.getsize(os.path.join(out, fn))
    print(f"[export] params={n_params:,}  on-disk={total_bytes/1e9:.2f} GB")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default="runs/genesis-lora")
    ap.add_argument("--out", default="release/Genesis-1.7B")
    a = ap.parse_args()
    build(a.base, a.adapter, a.out)
