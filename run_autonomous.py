#!/usr/bin/env python
"""
GENESIS — autonomous pipeline orchestrator (idempotent, resumable).

Stages, each independently re-runnable:
  1. experiments   : run real ELR experiments -> reports/EXPERIMENTS.jsonl
  2. dataset       : build SFT dataset -> datasets/genesis_sft_{train,val,test}.jsonl
  3. baseline      : GenesisBench baseline -> reports/BASELINE_*.json
  4. train         : LoRA SFT -> runs/genesis-lora
  5. export        : merge LoRA -> release/Genesis-1.7B
  6. quantize      : GGUF Q4_K_M/Q5_K_M/Q8_0 -> release/Genesis-1.7B-GGUF
  7. evaluate      : GenesisBench after training -> reports/EVALUATION.json
  8. publish       : upload to Hugging Face (only if qualification criteria pass)

This script does NOT auto-publish unless --publish is passed AND the qualification
gate passes. It never fabricates results.

Usage:
  python run_autonomous.py --stage all
  python run_autonomous.py --stage train --publish
"""
from __future__ import annotations
import os, sys, json, argparse, subprocess

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HOME", "/home/matthieu/.cache/huggingface")

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
VENV_PY = os.path.join(ROOT, ".venv", "bin", "python")


def run(cmd, **kw):
    print(">>", " ".join(cmd))
    return subprocess.run(cmd, **kw)


def stage_experiments():
    run([VENV_PY, "genesis/experiments/elr_harness.py"],
        env={**os.environ, "ELR_OUT": "reports/EXPERIMENTS.jsonl"})


def stage_dataset():
    run([VENV_PY, "genesis/data/build_dataset.py"])


def stage_baseline(model="Qwen/Qwen3-1.7B", out="reports/BASELINE.json"):
    run([VENV_PY, "genesis/evaluation/evaluate.py", "--model", model, "--out", out])


def stage_train():
    run(["bash", "scripts/run_training.sh"])


def stage_export():
    run([VENV_PY, "genesis/export/export.py", "--base", "Qwen/Qwen3-1.7B",
         "--adapter", "runs/genesis-lora", "--out", "release/Genesis-1.7B"])


def stage_quantize():
    run([VENV_PY, "genesis/export/quantize_gguf.py", "--model", "release/Genesis-1.7B",
         "--llama", "/opt/llama.cpp", "--out", "release/Genesis-1.7B-GGUF"])


def stage_evaluate():
    run([VENV_PY, "genesis/evaluation/evaluate.py", "--model", "release/Genesis-1.7B",
         "--out", "reports/EVALUATION.json"])


def qualification_gate():
    """Check minimal publication criteria (mission §28). Returns (ok, reasons)."""
    reasons = []
    # 1. evaluation exists and shows improvement over baseline
    try:
        with open("reports/BASELINE.json") as f:
            base = json.load(f)["mean_score"]
    except Exception:
        try:
            with open("reports/BASELINE_qwen3_1.7b.json") as f:
                base = json.load(f)["mean_score"]
        except Exception:
            base = None; reasons.append("baseline missing")
    try:
        with open("reports/EVALUATION.json") as f:
            ev = json.load(f)["mean_score"]
    except Exception:
        ev = None; reasons.append("post-training evaluation missing")

    if base is not None and ev is not None:
        if ev <= base:
            reasons.append(f"no measured improvement ({ev} <= {base})")
    # 2. merged artifact exists and loads (export smoke)
    if not os.path.isfile("release/Genesis-1.7B/export_smoke.json"):
        reasons.append("export smoke test missing")
    # 3. weights actually changed (adapter trained)
    if not os.path.isdir("runs/genesis-lora"):
        reasons.append("trained adapter missing")

    ok = len(reasons) == 0
    return ok, reasons


def stage_publish():
    ok, reasons = qualification_gate()
    print("[publish] qualification gate:", "PASS" if ok else "FAIL")
    for r in reasons:
        print("   -", r)
    if not ok:
        print("[publish] NOT publishing: minimal criteria not met. Keeping artifacts local.")
        return
    # user-authorized publication to Twyx-22 namespace
    pub = os.path.join(ROOT, "genesis", "release", "publish.py")
    if os.path.isfile(pub):
        run([VENV_PY, pub])
    else:
        print("[publish] publish.py not found; run genesis/release/publish.py manually.")


STAGES = {
    "experiments": stage_experiments,
    "dataset": stage_dataset,
    "baseline": stage_baseline,
    "train": stage_train,
    "export": stage_export,
    "quantize": stage_quantize,
    "evaluate": stage_evaluate,
    "publish": stage_publish,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    help="one of " + ",".join(STAGES) + " or 'all'")
    ap.add_argument("--publish", action="store_true", help="include publish stage")
    a = ap.parse_args()

    order = ["experiments", "dataset", "baseline", "train", "export", "quantize", "evaluate"]
    if a.publish:
        order.append("publish")

    if a.stage == "all":
        for s in order:
            print(f"\n=== STAGE {s} ===")
            STAGES[s]()
    else:
        print(f"\n=== STAGE {a.stage} ===")
        STAGES[a.stage]()


if __name__ == "__main__":
    main()
