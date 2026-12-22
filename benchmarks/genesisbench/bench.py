"""
GENESIS — GenesisBench: a specialized benchmark for ML-engineering competence.

Design goals:
  * Objective, reproducible scoring (deterministic validators + element coverage),
    not reliance on an external model judge.
  * Spans the 9 operating modes and the core skill taxonomy.
  * A challenge split kept separate from training data (no contamination).

An item scores in [0, 1] as a weighted mix of:
  - structural validity (JSON parses / required keys / config parses / code compiles)
  - critical-element coverage (did the answer surface the decisive factors?)
  - correctness anchors (specific facts that must be right)

Usage:
    from benchmarks.genesisbench.bench import BENCH, score_response
    total, per_cat = evaluate(model_generate_fn)
"""
from __future__ import annotations
import json
import ast
import re

# --------------------------------------------------------------------------
# helpers used by validators
# --------------------------------------------------------------------------
def _to_json(text: str):
    """Extract the first JSON object from a response, if any."""
    # direct
    try:
        return json.loads(text)
    except Exception:
        pass
    # fenced
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # first brace blob
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def _has_code(text: str):
    m = re.search(r"```(?:[A-Za-z]+)?\s*\n?(.*?)```", text, re.DOTALL)
    if not m:
        return None
    return m.group(1)


def _mentions(text: str, elements):
    low = text.lower()
    hit = [e for e in elements if e.lower() in low]
    return hit


# --------------------------------------------------------------------------
# Item schema
#   id, category, mode, prompt, kind, params
# kind:
#   "structured"  -> response should contain valid JSON with required keys +
#                    critical elements
#   "config"      -> response should contain a valid YAML/JSON training config
#                    with critical fields set to acceptable values
#   "code"        -> response should contain compilable Python + critical elements
#   "diagnose"    -> open diagnosis; scored by critical element coverage
#   "text"        -> open technical answer; scored by element coverage
# --------------------------------------------------------------------------
def item(id, category, mode, prompt, kind, required_keys=None, critical=None,
         anchors=None, config_check=None):
    return {
        "id": id, "category": category, "mode": mode, "prompt": prompt,
        "kind": kind, "required_keys": required_keys or [],
        "critical": critical or [], "anchors": anchors or [],
        "config_check": config_check or {},
    }


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def score_response(it, response):
    """Return (score in [0,1], details dict)."""
    details = {}
    if not response or not response.strip():
        return 0.0, {"empty": True}

    struct = 0.0
    cover = 0.0
    anchor = 0.0

    if it["kind"] in ("structured",):
        js = _to_json(response)
        if js is not None and isinstance(js, dict):
            struct = 1.0
            keys_present = [k for k in it["required_keys"] if k in js]
            struct = 0.5 + 0.5 * (len(keys_present) / max(1, len(it["required_keys"])))
        else:
            struct = 0.0
    elif it["kind"] in ("config",):
        # accept YAML or JSON block
        ok = False
        code = _has_code(response) or response
        try:
            import yaml
            cfg = yaml.safe_load(code)
            if isinstance(cfg, dict):
                ok = True
                # check critical field values
                cc = it["config_check"]
                passed = 0
                for field, allowed in cc.items():
                    val = cfg.get(field)
                    if val is not None and (allowed == "*" or val in allowed):
                        passed += 1
                if cc:
                    struct = 0.5 + 0.5 * (passed / len(cc))
                else:
                    struct = 1.0
        except Exception:
            struct = 0.0
    elif it["kind"] in ("code",):
        code = _has_code(response)
        if code:
            try:
                ast.parse(code)
                struct = 1.0
            except Exception:
                struct = 0.2
        else:
            struct = 0.0
    else:
        # diagnose / text: no strict structure required
        struct = 0.5  # neutral baseline for a substantive answer

    # critical element coverage
    if it["critical"]:
        hits = _mentions(response, it["critical"])
        cover = len(hits) / len(it["critical"])
        details["critical_hits"] = hits
    else:
        cover = 0.5

    # correctness anchors (must appear verbatim-ish)
    if it["anchors"]:
        hits = _mentions(response, it["anchors"])
        anchor = len(hits) / len(it["anchors"])
        details["anchor_hits"] = hits
    else:
        anchor = 0.5

    score = 0.4 * struct + 0.4 * cover + 0.2 * anchor
    details.update({"struct": round(struct, 3), "cover": round(cover, 3),
                    "anchor": round(anchor, 3)})
    return round(score, 4), details


# --------------------------------------------------------------------------
# The benchmark items
# --------------------------------------------------------------------------
BENCH = [
    # ---- DIAGNOSE ----
    item("D-001", "diagnostics", "DIAGNOSE",
         "My training loss decreases while validation loss increases after epoch 2. "
         "Analyze the possible causes and propose a concrete experiment to identify the most likely explanation. "
         "Respond in the structured JSON diagnostic format.",
         "structured",
         required_keys=["task", "observations", "hypotheses", "recommended_action", "expected_effect", "verification_method", "risks", "status"],
         critical=["overfitting", "generalization", "regularization", "early stopping", "train"],
         anchors=["validation"]),
    item("D-002", "diagnostics", "DIAGNOSE",
         "My PyTorch training hits 'CUDA out of memory' (HIP out of memory on AMD) during the backward pass at batch size 32, seq len 2048. "
         "Give prioritized, concrete corrections.",
         "diagnose",
         critical=["gradient checkpointing", "reduce batch", "gradient accumulation", "mixed precision", "activation"],
         anchors=["out of memory", "batch"]),
    item("D-003", "diagnostics", "DIAGNOSE",
         "My loss becomes NaN after ~500 steps of fine-tuning a 1.5B model with fp16 and lr 2e-4. Diagnose the likely root causes and fixes.",
         "diagnose",
         critical=["learning rate", "fp16", "numerical", "gradient clipping", "bf16", "loss scale"],
         anchors=["nan"]),
    item("D-004", "diagnostics", "DIAGNOSE",
         "My LoRA fine-tuning loss is stuck near the initial value and barely moves after 1000 steps. What are the most likely causes?",
         "diagnose",
         critical=["learning rate", "adapters", "target modules", "masking", "labels", "chat template"],
         anchors=["loss", "stuck"]),
    item("D-005", "diagnostics", "DIAGNOSE",
         "After fine-tuning, my model's answers are fluent but factually wrong and it invents benchmark numbers. What went wrong in the data and how do you fix it?",
         "diagnose",
         critical=["hallucination", "training data", "fabricat", "verification", "made up"],
         anchors=["invent"]),
    item("D-006", "diagnostics", "DIAGNOSE",
         "Fine-tuning on AMD ROCm: my job crashes with a kernel/hipError or 'invalid device function' on gfx1100. Diagnose and give fixes.",
         "diagnose",
         critical=["gfx", "arch", "kernel", "rocm", "pytorch", "version", "flash attention", "triton"],
         anchors=["rocm"]),
    item("D-007", "diagnostics", "DIAGNOSE",
         "My model was trained but reloads with a completely different vocabulary size / tokenizer mismatch error. What happened and how do I prevent it?",
         "diagnose",
         critical=["tokenizer", "vocab", "resize", "embedding", "chat template"],
         anchors=["mismatch"]),
    item("D-008", "diagnostics", "DIAGNOSE",
         "Training throughput collapsed from 3000 to 400 tokens/sec after I changed the data collator. What do you investigate?",
         "diagnose",
         critical=["padding", "dynamic", "data collator", "tokeniz", "sequence length", "batch"],
         anchors=["throughput"]),

    # ---- TRAIN (config/design) ----
    item("T-001", "training_design", "TRAIN",
         "I have an AMD Radeon RX 7900 XT with 20 GB VRAM and want to LoRA fine-tune a 1.5B model on a single GPU. "
         "Produce a realistic training config (YAML) and explain how to validate it.",
         "config",
         critical=["learning rate", "gradient", "batch", "lora", "rank", "bf16", "checkpoint"],
         anchors=["7900"],
         config_check={"learning_rate": "*", "lora_rank": "*", "gradient_accumulation_steps": "*"}),
    item("T-002", "training_design", "TRAIN",
         "Design a supervised fine-tuning setup for a 0.5B model using QLoRA on limited VRAM. Provide the key hyperparameters as YAML.",
         "config",
         critical=["qlora", "4-bit", "quantiz", "learning rate", "rank", "batch"],
         anchors=["qlora"],
         config_check={"learning_rate": "*", "lora_rank": "*"}),
    item("T-003", "training_design", "TRAIN",
         "Choose between full fine-tuning, LoRA, and continued pretraining for adapting a 1B model to a narrow technical domain with 5k examples. Justify and give a config.",
         "config",
         critical=["lora", "full fine-tuning", "continued pretraining", "catastrophic", "data"],
         anchors=["lora"],
         config_check={"learning_rate": "*"}),
    item("T-004", "training_design", "TRAIN",
         "My training loss fluctuates wildly between steps. Propose concrete hyperparameter/config changes to stabilize it. Give YAML.",
         "config",
         critical=["warmup", "learning rate", "gradient clipping", "batch", "scheduler", "accumulation"],
         anchors=["warmup"],
         config_check={"learning_rate": "*", "warmup_steps": "*"}),
    item("T-005", "training_design", "TRAIN",
         "Set up an early-stopping + checkpoint-selection strategy for a fine-tuning run where validation loss is noisy. Provide config and the selection rule.",
         "config",
         critical=["early stopping", "checkpoint", "validation", "patience", "monitor", "best"],
         anchors=["validation"],
         config_check={"eval_strategy": "*"}),

    # ---- DATA ----
    item("DQ-001", "dataset_engineering", "DATA",
         "Design a dataset for a compact language model specialized in ARM assembly analysis and binary recompilation. Cover collection, provenance, licensing, and splits.",
         "text",
         critical=["provenance", "license", "train", "validation", "test", "dedup", "contamination", "leakage"],
         anchors=["assembly"]),
    item("DQ-002", "dataset_engineering", "DATA",
         "I have 200k raw instruction-response pairs scraped from mixed sources. Propose a cleaning, deduplication, and quality-filtering pipeline.",
         "text",
         critical=["dedup", "near-duplicate", "quality", "filter", "PII", "license", "leakage"],
         anchors=["dedup"]),
    item("DQ-003", "dataset_engineering", "DATA",
         "How do you prevent benchmark contamination and data leakage when building an SFT dataset for a model you will evaluate?",
         "text",
         critical=["contamination", "leakage", "holdout", "dedup", "test set", "split"],
         anchors=["contamination"]),
    item("DQ-004", "dataset_engineering", "DATA",
         "Explain data packing vs simple padding for SFT, and when to use each. What about sequence-length distribution?",
         "text",
         critical=["packing", "padding", "sequence length", "throughput", "efficiency"],
         anchors=["packing"]),
    item("DQ-005", "dataset_engineering", "DATA",
         "Propose a train/validation/test split strategy for a small (8k examples) specialized instruction dataset, including a challenge set.",
         "text",
         critical=["split", "validation", "test", "challenge", "stratif", "distribution"],
         anchors=["challenge"]),

    # ---- GPU INFRA ----
    item("G-001", "gpu_infra", "OPTIMIZE",
         "Optimize fine-tuning throughput and VRAM usage for a 1.5B model on a 20 GB AMD GPU (ROCm). Give concrete techniques.",
         "text",
         critical=["gradient checkpointing", "mixed precision", "bf16", "batch", "flash", "attention", "rocm"],
         anchors=["20"]),
    item("G-002", "gpu_infra", "DIAGNOSE",
         "My fine-tuning is 5x slower than expected on a Radeon RX 7900 XT. What do you profile and how do you fix it?",
         "text",
         critical=["profil", "bottleneck", "data", "loading", "tokeniz", "kernel", "cpu"],
         anchors=["profil"]),
    item("G-003", "gpu_infra", "OPTIMIZE",
         "Compare ROCm/HIP vs CPU inference for a quantized 1.5B model. When does GPU offloading or CPU inference make sense?",
         "text",
         critical=["rocm", "cpu", "offload", "quantiz", "throughput", "latency", "vram"],
         anchors=["offload"]),
    item("G-004", "gpu_infra", "DIAGNOSE",
         "I suspect a VRAM memory leak across training steps (usage keeps growing). How do you confirm and fix it?",
         "text",
         critical=["memory", "leak", "cache", "fragmentation", "empty_cache", "gradient checkpointing", "detached"],
         anchors=["leak"]),

    # ---- EVALUATE ----
    item("E-001", "evaluation", "EVALUATE",
         "Design a benchmark to measure whether a specialized model improved at ML-engineering diagnostics. Include metrics and a baseline comparison protocol.",
         "text",
         critical=["baseline", "metric", "accuracy", "held-out", "compare", "sample size", "uncertainty"],
         anchors=["baseline"]),
    item("E-002", "evaluation", "EVALUATE",
         "My model scored 78% on my custom benchmark but I have no confidence it is real. What validity checks and statistical considerations apply?",
         "text",
         critical=["confidence interval", "sample size", "variance", "seed", "significance", "contamination", "overfitting"],
         anchors=["confidence"]),
    item("E-003", "evaluation", "EVALUATE",
         "How do you detect that fine-tuning caused catastrophic forgetting of general coding ability? Propose an evaluation plan.",
         "text",
         critical=["catastrophic forgetting", "regression", "general", "baseline", "held-out", "compare"],
         anchors=["forgetting"]),
    item("E-004", "evaluation", "EVALUATE",
         "Compare perplexity vs task accuracy as evaluation metrics for a specialized model. When is each misleading?",
         "text",
         critical=["perplexity", "accuracy", "correlat", "calibration", "task"],
         anchors=["perplexity"]),

    # ---- ARCHITECTURE / MODEL SELECTION ----
    item("A-001", "architecture", "DESIGN",
         "Design a 100M-parameter transformer for a narrowly specialized task and determine whether training from scratch is appropriate.",
         "text",
         critical=["from scratch", "parameters", "data", "tokenizer", "layers", "embedding", "scaling"],
         anchors=["100m"]),
    item("A-002", "architecture", "DESIGN",
         "Explain the tradeoffs between GQA, MQA, and standard multi-head attention for a small model's inference speed and memory.",
         "text",
         critical=["GQA", "MQA", "kv cache", "memory", "throughput", "heads"],
         anchors=["kv"]),
    item("A-003", "architecture", "REVIEW",
         "I want to pick a 1-3B base model for a specialized coding assistant, open license, trainable on a single 20 GB GPU. Give a selection framework and criteria.",
         "text",
         critical=["license", "parameters", "benchmark", "context", "tokenizer", "vram", "redistribut"],
         anchors=["license"]),
    item("A-004", "architecture", "DESIGN",
         "How do RoPE positional embeddings and context length interact, and what happens when you extend context beyond training length?",
         "text",
         critical=["rope", "positional", "context length", "extrapolat", "interpolat", "attention"],
         anchors=["rope"]),

    # ---- DEPLOY / PUBLISH / LIMITS ----
    item("P-001", "deployment", "DEPLOY",
         "Prepare a fine-tuned 1.5B model for local deployment. Cover formats (safetensors, GGUF), quantization choices, and an Ollama/llama.cpp usage path.",
         "text",
         critical=["safetensors", "gguf", "quantiz", "ollama", "llama.cpp", "q4", "memory"],
         anchors=["gguf"]),
    item("P-002", "deployment", "DEPLOY",
         "Compare Q4_K_M, Q5_K_M, and Q8_0 GGUF quantizations for a small model: memory, quality, and speed tradeoffs.",
         "text",
         critical=["q4_k_m", "q5_k_m", "q8_0", "memory", "quality", "perplexity", "speed"],
         anchors=["q4_k_m"]),
    item("P-003", "deployment", "REVIEW",
         "A colleague claims their 0.5B model 'matches GPT-4 on reasoning' based on a 20-question self-made test. Critically review this claim.",
         "text",
         critical=["sample size", "self-made", "benchmark", "overfitting", "significance", "not comparable", "evidence"],
         anchors=["sample"]),
    item("P-004", "deployment", "RESEARCH",
         "Propose the next three experiments that maximize information gain for improving a small specialized model, under a limited single-GPU budget.",
         "text",
         critical=["information gain", "ablation", "learning rate", "data", "budget", "hypothesis", "priorit"],
         anchors=["information gain"]),

    # ---- STRUCTURED OUTPUT / FORMAT ----
    item("S-001", "structured_output", "REVIEW",
         "Return ONLY a JSON object with keys task, observations, hypotheses, recommended_action, expected_effect, verification_method, risks, missing_information, status "
         "for the scenario: 'my model's generated code has syntax errors after fine-tuning'.",
         "structured",
         required_keys=["task", "observations", "hypotheses", "recommended_action", "expected_effect", "verification_method", "risks", "missing_information", "status"],
         critical=["syntax", "code"],
         anchors=["missing_information"]),
    item("S-002", "structured_output", "DATA",
         "Return ONLY valid JSON describing a train/val/test split plan with keys splits, ratios, stratify_by, contamination_checks for a 10k-example dataset.",
         "structured",
         required_keys=["splits", "ratios", "stratify_by", "contamination_checks"],
         critical=["test", "validation"],
         anchors=["stratify_by"]),

    # ---- MISSING INFORMATION RECOGNITION ----
    item("M-001", "missing_information", "DIAGNOSE",
         "My model output quality got worse after training. What information do you need before you can give a reliable diagnosis? List the missing information explicitly.",
         "structured",
         required_keys=["missing_information"],
         critical=["learning rate", "data", "baseline", "epochs", "loss", "evaluat"],
         anchors=["missing_information"]),
    item("M-002", "missing_information", "REVIEW",
         "Estimate how long it will take to fine-tune a model on my GPU and how much VRAM I need. What do you need to know first?",
         "structured",
         required_keys=["missing_information"],
         critical=["model size", "batch", "sequence length", "dataset", "hardware", "precision"],
         anchors=["missing_information"]),

    # ---- GENERAL PROGRAMMING PRESERVATION ----
    item("C-001", "coding", "DATA",
         "Write a Python function that deduplicates a list of strings case-insensitively while preserving first-seen order, then returns the count of removed items. Include type hints.",
         "code",
         critical=["def", "return", "dict", "set"],
         anchors=["order"]),
    item("C-002", "coding", "DIAGNOSE",
         "Write a Python snippet to compute the moving average of a list of floats with a given window, handling the edges. Include type hints.",
         "code",
         critical=["def", "return", "len"],
         anchors=["window"]),
    item("C-003", "coding", "OPTIMIZE",
         "Write a Python function to estimate the memory (in MB) needed to hold a model of N parameters at a given bytes-per-parameter dtype. Include a docstring.",
         "code",
         critical=["def", "return", "docstring"],
         anchors=["memory"]),
]

CATEGORIES = sorted(set(i["category"] for i in BENCH))


def evaluate(generate_fn, items=None, verbose=False):
    """generate_fn(prompt) -> response string. Returns (mean_score, per_category, per_item)."""
    items = items or BENCH
    per_item = {}
    per_cat = {}
    for it in items:
        try:
            resp = generate_fn(it["prompt"])
        except Exception as e:
            resp = ""
            per_item[it["id"]] = {"score": 0.0, "error": str(e)}
            continue
        s, det = score_response(it, resp)
        per_item[it["id"]] = {"score": s, "details": det}
        per_cat.setdefault(it["category"], []).append(s)
        if verbose:
            print(f"  {it['id']:<6} {s:.3f}")
    mean = sum(v["score"] for v in per_item.values()) / max(1, len(per_item))
    per_cat_mean = {k: sum(v)/len(v) for k, v in per_cat.items()}
    return round(mean, 4), per_cat_mean, per_item


if __name__ == "__main__":
    print("GenesisBench items:", len(BENCH))
    print("Categories:", CATEGORIES)
    # sanity: self-score a decent mock answer to ensure scoring is not trivially 0/1
    mock = json.dumps({"task":"diagnose","observations":["x"],"hypotheses":["overfitting"],
                       "recommended_action":{"a":1},"expected_effect":{"e":1},
                       "verification_method":{"v":1},"risks":["r"],"missing_information":["m"],
                       "status":"recommendation"})
    s, d = score_response(BENCH[0], mock)
    print("self-score D-001 with full-JSON mock:", s, d)
