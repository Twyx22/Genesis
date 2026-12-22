"""
GENESIS — GGUF export + quantization via llama.cpp.

Requires a llama.cpp checkout with `convert_hf_to_gguf.py` and a built
`llama-quantize` binary (CPU is sufficient for quantization).

Steps:
  1. Convert merged HF model -> f16 GGUF
  2. Quantize -> Q4_K_M, Q5_K_M, Q8_0
  3. Report artifact sizes

Usage:
  python genesis/export/quantize_gguf.py --model release/Genesis-1.7B \
      --llama /opt/llama.cpp --out release/Genesis-1.7B-GGUF
"""
from __future__ import annotations
import os, sys, glob, shutil, subprocess, argparse, json

QUANTS = ["Q4_K_M", "Q5_K_M", "Q8_0"]


def find_quantize_binary(llama_dir):
    # prefer a system binary on PATH (e.g. /usr/bin/llama-quantize)
    for name in ["llama-quantize", "quantize"]:
        p = shutil.which(name)
        if p:
            return p
    for cand in ["llama-quantize", "quantize", "build/bin/llama-quantize",
                 "build/bin/quantize"]:
        p = os.path.join(llama_dir, cand)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    # search build dir
    hits = glob.glob(os.path.join(llama_dir, "**", "*quantize*"), recursive=True)
    for h in hits:
        if os.path.isfile(h) and os.access(h, os.X_OK) and "quantize" in os.path.basename(h):
            return h
    return None


def find_convert_script(llama_dir):
    for cand in ["convert_hf_to_gguf.py", "convert.py"]:
        p = os.path.join(llama_dir, cand)
        if os.path.isfile(p):
            return p
    hits = glob.glob(os.path.join(llama_dir, "**", "convert_hf_to_gguf.py"), recursive=True)
    return hits[0] if hits else None


def run(cmd):
    print(">>", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f"command failed: {cmd}")
    return r.stdout


def main(model, llama_dir, out):
    os.makedirs(out, exist_ok=True)
    conv = find_convert_script(llama_dir)
    quant_bin = find_quantize_binary(llama_dir)
    if not conv:
        raise SystemExit("convert_hf_to_gguf.py not found in " + llama_dir)
    if not quant_bin:
        raise SystemExit("llama-quantize binary not found in " + llama_dir)

    name = os.path.basename(os.path.normpath(model))
    f16 = os.path.join(out, f"{name}-f16.gguf")
    print(f"[gguf] converting {model} -> {f16}")
    run([sys.executable, conv, model, "--outfile", f16, "--outtype", "f16"])

    report = {}
    for q in QUANTS:
        qfile = os.path.join(out, f"{name}-{q}.gguf")
        print(f"[gguf] quantizing -> {qfile}")
        run([quant_bin, f16, qfile, q])
        report[q] = {"path": qfile, "bytes": os.path.getsize(qfile)}
    report["f16"] = {"path": f16, "bytes": os.path.getsize(f16)}

    for k, v in report.items():
        print(f"  {k:<8} {v['bytes']/1e9:.2f} GB  {v['path']}")
    with open(os.path.join(out, "gguf_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("[gguf] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama", default="/opt/llama.cpp")
    ap.add_argument("--out", default="release/Genesis-1.7B-GGUF")
    a = ap.parse_args()
    main(a.model, a.llama, a.out)
