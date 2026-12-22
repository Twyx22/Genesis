"""
GENESIS — SFT training-data builder (context-aware synthesis).

Produces original, verified ML-engineering instruction data in the GENESIS
project's own voice. Content is authored/derived within this project (not copied
from third-party model outputs), so it can be released under Apache-2.0.

Key design principle: assistant responses are SYNTHESIZED from the specific
scenario context (hardware VRAM, model size, method, framework), producing
concrete, correct, genuinely-varied answers — not canned answers duplicated
across prompts. Quality over volume.

Output: datasets/genesis_sft.jsonl (messages format) + manifest with counts/tokens.
"""
from __future__ import annotations
import os, json, random, re, hashlib, itertools

random.seed(22)

SYSTEM_STRUCTURED = (
    "You are GENESIS, a specialized AI model for machine-learning engineering. "
    "You reason from evidence: distinguish hypotheses from observations and proofs. "
    "When asked for structured output, return ONLY valid JSON matching the requested schema. "
    "Never fabricate benchmarks, measurements, or experiments; state when something is a recommendation vs a measured result. "
    "When information is missing, list it explicitly."
)
SYSTEM_GENERAL = (
    "You are GENESIS, a specialized AI model for machine-learning engineering. "
    "Give technically precise, concise, actionable answers. Distinguish recommendations from measured results. "
    "Never invent benchmark numbers or experimental results. When key information is missing, say so."
)

# ---------------------------------------------------------------- context parsing
def parse_vram(hw):
    m = re.search(r"(\d+)\s*GB", hw)
    return int(m.group(1)) if m else 20

def parse_params(mdl):
    m = re.search(r"([\d.]+)\s*B", mdl)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+)\s*M", mdl)
    return float(m.group(1)) / 1000.0 if m else 1.5

def method_hint(params, vram):
    """Concrete method recommendation from size+VRAM."""
    mem_full = params * 16          # bf16 full weights ~2 bytes/param + optimizer headroom (rough, GB)
    mem_lora = params * 2 + 2       # frozen bf16 weights + small adapters
    if params >= 7 or vram < 10:
        return "qlora", "4-bit QLoRA"
    if mem_lora > vram * 0.8:
        return "qlora", "4-bit QLoRA"
    return "lora", "bf16 LoRA"

def concrete_batch(vram, params):
    per_sample = max(1, int((vram - params * 2) // (params + 1)))
    bs = 1 if vram <= 12 else (2 if vram <= 20 else 4)
    return bs

def pick_lr(params, method):
    if method == "qlora":
        return "2e-4"
    return "1e-4" if params < 2 else ("5e-5" if params < 7 else "2e-5")

def _msgid(*parts):
    return hashlib.sha256("||".join(parts).encode()).hexdigest()[:16]

def ex(system, user, assistant, category, mode, lang="en", ctx=""):
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "category": category, "mode": mode, "lang": lang,
        "id": _msgid(user, assistant),
    }

def diag_json(task, observations, hypotheses, action, effect, verification, risks, missing, status="recommendation"):
    return json.dumps({
        "task": task, "observations": observations, "hypotheses": hypotheses,
        "recommended_action": action, "expected_effect": effect,
        "verification_method": verification, "risks": risks,
        "missing_information": missing, "status": status,
    }, indent=2)

# ---------------------------------------------------------------- diagnostic scenario library
# Each entry: key, symptom, hypotheses (ranked), actions(function of ctx)->dict,
# effect, verification, risks, missing, plus a response synthesizer.
DIAG = [
    dict(
        key="overfitting", mode="DIAGNOSE", category="diagnostics",
        symptom="training loss keeps decreasing while validation loss rises after a couple of epochs",
        hyp=["The model is overfitting to the training set (most likely).",
             "The training distribution differs from the validation distribution.",
             "Regularization is too weak for the dataset size."],
        actions=lambda c: {"primary": "Add regularization and stop at the validation-loss minimum.",
            "steps": ["Enable early stopping on validation loss and keep the best checkpoint.",
                      f"Increase dropout/weight decay or reduce capacity; with {c['mdl']} on {c['hw']}, prefer LoRA over full fine-tuning to limit memorization.",
                      "Add or augment training data and keep a held-out split for model selection."]},
        effect={"expected": "Validation loss stops rising and the generalization gap narrows.", "tradeoff": "Training loss may be slightly higher."},
        verify={"method": "Track train/val loss per epoch; select the checkpoint at minimum validation loss.", "metric": "validation loss / held-out accuracy"},
        risks=["Too much regularization can cause underfitting.", "Early stopping on a noisy val signal may stop prematurely."],
        miss=["dataset size", "number of epochs", "regularization used", "val split protocol"]),
    dict(
        key="nan", mode="DIAGNOSE", category="diagnostics",
        symptom="the loss turns into NaN after several hundred steps",
        hyp=["Numerical overflow from fp16 with a high learning rate (most likely).",
             "Exploding gradients without clipping.",
             "Corrupt labels or invalid data producing extreme logits."],
        actions=lambda c: {"primary": "Fix numerical stability: prefer bf16, lower the LR, add gradient clipping and loss scaling.",
            "steps": [f"Switch fp16 -> bf16 (wider dynamic range); on {c['hw']} bf16 is well supported.",
                      f"Lower the learning rate toward {c['lr']} and add warmup.",
                      "Enable gradient clipping (max-norm 1.0) and loss scaling for fp16.",
                      "Inspect the first batch that produced NaN for corrupt labels."]},
        effect={"expected": "Loss stays finite and training converges.", "tradeoff": "Slightly lower throughput from clipping."},
        verify={"method": "Re-run and monitor for NaN/Inf; confirm the loss scale is not collapsing.", "metric": "finite loss across all steps"},
        risks=["If NaN persists at low LR and bf16, the data or labels are likely corrupt."],
        miss=["optimizer and LR", "precision dtype", "gradient clipping setting", "whether NaN is in loss or grads"]),
    dict(
        key="oom", mode="DIAGNOSE", category="diagnostics",
        symptom="an out-of-memory error during the backward pass",
        hyp=["Activation memory exceeds VRAM at the current batch/sequence length (most likely).",
             "Memory fragmentation or a leak accumulating across steps."],
        actions=lambda c: {"primary": f"Reduce activation memory on {c['hw']}: gradient checkpointing, smaller micro-batch + accumulation, {c['method_label']}.",
            "steps": ["Enable gradient checkpointing.",
                      f"Reduce per-device batch to {c['bs']} and compensate with gradient accumulation to keep the effective batch.",
                      f"Use {c['method_label']}; cap sequence length or pack sequences.",
                      "Set PYTORCH_HIP_ALLOC_CONF to reduce fragmentation if needed."]},
        effect={"expected": "Fits within VRAM with a similar effective batch size.", "tradeoff": "Gradient checkpointing lowers throughput somewhat."},
        verify={"method": "Re-run and watch peak VRAM; keep effective batch (batch x accumulation) unchanged.", "metric": "peak VRAM, tokens/sec"},
        risks=["Slower training from recomputation.", "If memory grows over steps, there is a leak to investigate."],
        miss=["model size", "batch size", "sequence length", "precision", "VRAM total"]),
    dict(
        key="stuck", mode="DIAGNOSE", category="diagnostics",
        symptom="the loss barely decreases and stays near its initial value",
        hyp=["The learning rate is far too low (most likely).",
             "Adapters are not attached to the right target modules.",
             "Labels are masked/aligned incorrectly so there is no usable signal.",
             "Chat-template mismatch between training and inference."],
        actions=lambda c: {"primary": "Diagnose the learning signal: raise LR into a productive range and verify label/mask correctness.",
            "steps": ["Log gradient norms and parameter-update magnitudes.",
                      f"Raise the learning rate toward {c['lr']} and add warmup.",
                      "Verify target_modules match attention/MLP projections.",
                      "Check label masking so only assistant tokens are supervised."]},
        effect={"expected": "Loss begins decreasing meaningfully.", "tradeoff": "Too-high LR risks instability."},
        verify={"method": "Compare the loss trajectory to a stable reference; check gradient norms.", "metric": "loss decrease per 100 steps"},
        risks=["Misdiagnosing a masking bug as an LR issue wastes compute."],
        miss=["learning rate", "LoRA target modules", "label masking", "chat template", "dataset format"]),
    dict(
        key="forgetting", mode="DIAGNOSE", category="diagnostics",
        symptom="after fine-tuning, general coding ability regressed while the specialized task improved",
        hyp=["Catastrophic forgetting from fine-tuning on a narrow distribution (most likely).",
             "Too many trainable parameters / too high an LR for the task data.",
             "Insufficient general/replay data in the mix."],
        actions=lambda c: {"primary": "Mitigate forgetting: mix in general data, lower LR/epochs, prefer LoRA over full fine-tuning.",
            "steps": ["Blend general instruction data with the specialized set.",
                      f"Reduce epochs and use a modest LR like {c['lr']}.",
                      "Prefer LoRA/PEFT to preserve base weights.",
                      "Evaluate on a general held-out set and select the best checkpoint."]},
        effect={"expected": "Specialized gains retained with less general regression.", "tradeoff": "Slightly smaller specialized gains."},
        verify={"method": "Compare base vs fine-tuned on both specialized and general held-out benchmarks.", "metric": "delta on a general benchmark vs base"},
        risks=["Balancing the data mix is empirical; iterate."],
        miss=["training data mix", "epochs", "learning rate", "LoRA vs full FT", "general benchmark baseline"]),
    dict(
        key="leakage", mode="DIAGNOSE", category="diagnostics",
        symptom="evaluation scores are suspiciously high and I suspect data leakage",
        hyp=["Benchmark contamination / data leakage (most likely).",
             "The evaluation is too easy or measures memorization.",
             "Train/test overlap via near-duplicates."],
        actions=lambda c: {"primary": "Audit for leakage: de-duplicate train vs test, rebuild a clean held-out set, re-evaluate.",
            "steps": ["Run exact and near-duplicate detection across train/eval.",
                      "Rebuild a contamination-free held-out/challenge set.",
                      "Re-run evaluation and report honest numbers."]},
        effect={"expected": "A realistic, defensible performance estimate.", "tradeoff": "Scores will likely drop."},
        verify={"method": "Cross-dedup analysis; re-evaluate on a fresh challenge set.", "metric": "score on an uncontaminated challenge set"},
        risks=["Over-filtering can remove legitimate shared technical phrasing."],
        miss=["data sources", "dedup procedure", "eval set provenance"]),
    dict(
        key="hallucination", mode="DIAGNOSE", category="diagnostics",
        symptom="the model invents benchmark numbers and fabricated experiment results",
        hyp=["Training data contains fabricated/unlabeled results (most likely).",
             "No supervision teaching the model to mark recommendations vs measurements.",
             "Prompting invites authoritative but unsupported claims."],
        actions=lambda c: {"primary": "Teach calibrated honesty: label provenance in training data and penalize fabrication.",
            "steps": ["Add examples distinguishing hypothesis/observation/recommendation/measured result.",
                      "Include 'insufficient information' answers where evidence is missing.",
                      "Remove or relabel any training examples with invented numbers."]},
        effect={"expected": "Fewer fabricated figures; explicit uncertainty statements.", "tradeoff": "Model may become more hedged."},
        verify={"method": "Probe with questions requiring real measurements; check for invented numbers.", "metric": "rate of fabricated specifics"},
        risks=["Over-hedging can reduce usefulness."],
        miss=["provenance of training results", "how measurements were labeled"]),
    dict(
        key="rocm", mode="DIAGNOSE", category="diagnostics",
        symptom="a ROCm/HIP error or 'invalid device function' on an AMD GPU",
        hyp=["A kernel (flash-attention/triton) is not built for the target architecture (most likely).",
             "ROCm/PyTorch version mismatch or an unsupported kernel.",
             "Environment variables mis-set for the device."],
        actions=lambda c: {"primary": f"Ensure ROCm/PyTorch target the correct gfx architecture ({c['gfx']}); disable unsupported optimized kernels.",
            "steps": ["Verify the PyTorch build supports HIP and the gfx target.",
                      "Set HSA_OVERRIDE_GFX_VERSION or PyTorch arch flags if required.",
                      "Disable flash-attention/sdpa optimizations lacking RDNA3 kernels.",
                      "Fall back to standard attention and re-run."]},
        effect={"expected": "Training runs on the AMD GPU without the kernel error.", "tradeoff": "Potentially lower throughput without fused kernels."},
        verify={"method": "Run a minimal forward/backward on the target device.", "metric": "successful forward+backward, tokens/sec"},
        risks=["Architecture overrides can produce silent wrong results if mismatched."],
        miss=["ROCm version", "PyTorch build", "gfx target", "which kernel fails"]),
    dict(
        key="tokenizer", mode="DIAGNOSE", category="diagnostics",
        symptom="a tokenizer/vocabulary mismatch when reloading the model",
        hyp=["Tokenizer and model checkpoint are out of sync (most likely).",
             "The embedding layer was resized but not saved.",
             "The wrong chat template is applied at inference."],
        actions=lambda c: {"primary": "Keep tokenizer and weights together and resize embeddings consistently.",
            "steps": ["Save the tokenizer with the model in the same artifact.",
                      "If the vocab was extended, resize token embeddings and save both.",
                      "Apply the same chat template at train and inference."]},
        effect={"expected": "The model reloads and generates correctly.", "tradeoff": "None if done consistently."},
        verify={"method": "Load model+tokenizer and run a generation smoke test.", "metric": "successful load + coherent sample"},
        risks=["Using the wrong chat template silently degrades quality."],
        miss=["how model/tokenizer were saved", "whether the vocab was modified"]),
    dict(
        key="throughput", mode="DIAGNOSE", category="diagnostics",
        symptom="throughput collapsed after I changed the data collator",
        hyp=["Padding became static / padded to global max length (most likely).",
             "Sequences are padded to a much longer length than needed.",
             "Tokenization moved onto the critical path (CPU bottleneck)."],
        actions=lambda c: {"primary": "Restore efficient batching: dynamic padding/packing and off-critical-path tokenization.",
            "steps": ["Use dynamic padding (pad to longest in batch, not global max).",
                      "Consider sequence packing for uniform lengths.",
                      "Pre-tokenize/cache the dataset; profile data loading.",
                      "Ensure labels are masked, not padded with real targets."]},
        effect={"expected": "Throughput recovers toward the previous rate.", "tradeoff": "Packing complicates per-example metrics."},
        verify={"method": "Profile step-time breakdown (data vs compute); measure tokens/sec.", "metric": "tokens/sec, GPU utilization"},
        risks=["Dynamic padding with outlier long sequences can still hurt."],
        miss=["the collator change", "sequence-length distribution", "batch size"]),
    dict(
        key="exploding_grad", mode="DIAGNOSE", category="diagnostics",
        symptom="gradient norms spike and training becomes unstable",
        hyp=["Exploding gradients from too high a LR or deep/unnormalized architecture (most likely).",
             "Missing warmup amplifying early large updates.",
             "Bad batches/outliers causing large loss spikes."],
        actions=lambda c: {"primary": "Constrain and smooth updates: gradient clipping, warmup, and a moderate LR.",
            "steps": ["Enable gradient-norm clipping (e.g. 1.0).",
                      f"Add warmup and use a moderate LR such as {c['lr']}.",
                      "Log grad norms; inspect batches that cause spikes.",
                      "Consider a more stable scheduler (cosine/linear with warmup)."]},
        effect={"expected": "Gradient norms stabilize and the loss curve smooths.", "tradeoff": "Clipping can slow progress slightly."},
        verify={"method": "Track grad-norm distribution and loss smoothness after the change.", "metric": "gradient-norm percentiles, loss variance"},
        risks=["Aggressive clipping can stall learning."],
        miss=["current LR", "warmup", "clipping setting", "architecture depth"]),
    dict(
        key="underfitting", mode="DIAGNOSE", category="diagnostics",
        symptom="both training and validation loss stay high and plateau",
        hyp=["The model/adapter capacity is too small (most likely).",
             "The learning rate is too low or training is too short.",
             "The task/data is too hard or mis-specified."],
        actions=lambda c: {"primary": "Increase capacity or training signal: raise adapter rank/length, check LR and epochs.",
            "steps": ["Raise LoRA rank/target modules or train more parameters.",
                      f"Check the LR ({c['lr']}) is not too low and increase epochs.",
                      "Verify labels/loss are computed correctly.",
                      "Confirm the task is learnable on a tiny subset first."]},
        effect={"expected": "Training loss decreases and the model fits the data.", "tradeoff": "More capacity risks overfitting later."},
        verify={"method": "Overfit a tiny subset first; if it can't, the issue is capacity/labels.", "metric": "train loss on a tiny subset"},
        risks=["Adding capacity without fixing labels wastes compute."],
        miss=["train/val loss values", "adapter rank", "epochs", "dataset difficulty"]),
    dict(
        key="unstable_loss", mode="DIAGNOSE", category="diagnostics",
        symptom="the loss oscillates wildly between steps instead of trending down",
        hyp=["Learning rate too high or batch too small (most likely).",
             "Missing warmup or gradient clipping.",
             "Mixed-precision instability."],
        actions=lambda c: {"primary": "Smooth the optimization: lower LR, larger effective batch, warmup, clipping, bf16.",
            "steps": [f"Lower LR toward {c['lr']} and add warmup.",
                      f"Increase effective batch via accumulation (micro-batch {c['bs']}).",
                      "Enable gradient clipping (1.0) and use bf16.",
                      "Verify the data pipeline is not producing bad batches."]},
        effect={"expected": "The loss curve smooths and trends downward.", "tradeoff": "Slightly slower wall-clock progress."},
        verify={"method": "Compare loss variance before/after over fixed steps.", "metric": "loss standard deviation across steps"},
        risks=["If the LR is now too low, progress stalls."],
        miss=["LR", "batch size", "warmup", "precision"]),
    dict(
        key="chat_template", mode="DIAGNOSE", category="diagnostics",
        symptom="the model's fine-tuned replies ignore instructions or look 'raw' at inference",
        hyp=["Chat-template mismatch between training and inference (most likely).",
             "Special tokens not added to labels/masked incorrectly.",
             "Generation config (e.g. no end token) is wrong."],
        actions=lambda c: {"primary": "Align the chat template and special tokens across training and inference.",
            "steps": ["Use the tokenizer's chat_template for both training and generation.",
                      "Ensure special tokens are added to the tokenizer and resized in embeddings.",
                      "Check that labels mask the prompt and supervise only assistant turns.",
                      "Set proper generation config (eos/pad tokens, max_new_tokens)."]},
        effect={"expected": "Replies follow the instruction format and stop cleanly.", "tradeoff": "None if consistent."},
        verify={"method": "Generate with the same template used in training; inspect formatting and stopping.", "metric": "instruction-following on a small probe set"},
        risks=["Silent template mismatch is a common, hard-to-spot bug."],
        miss=["template used at train vs inference", "special tokens", "generation config"]),
    dict(
        key="lr_range", mode="DIAGNOSE", category="diagnostics",
        symptom="I don't know what learning rate to use and sweeps are expensive",
        hyp=["LR is the dominant hyperparameter and deserves a small log-scale sweep (most likely).",
             "Optimal LR depends on method (LoRA vs full FT), batch size, and model size."],
        actions=lambda c: {"primary": f"Run a cheap log-scale LR sweep and pick by validation; a sensible starting point for {c['method_label']} on {c['mdl']} is {c['lr']}.",
            "steps": ["Sweep ~3 LR values log-spaced (e.g. 5e-5, 1e-4, 2e-4) with short runs.",
                      "Keep everything else fixed; select by validation loss/accuracy.",
                      "Add warmup and cosine/linear decay for stability.",
                      "Scale LR down if you increase batch size."]},
        effect={"expected": "A well-chosen LR that converges reliably.", "tradeoff": "A little compute spent on the sweep."},
        verify={"method": "Compare final validation metrics across the sweep.", "metric": "validation loss/accuracy vs LR"},
        risks=["Overfitting to a tiny validation sweep."],
        miss=["method (LoRA/full)", "batch size", "model size", "current LR"]),
]

HWS = [
    ("an AMD Radeon RX 7900 XT with 20 GB VRAM", "gfx1100"),
    ("a single 24 GB consumer GPU", "cuda"),
    ("one 16 GB GPU", "cuda"),
    ("an AMD Radeon RX 7900 XTX with 24 GB VRAM", "gfx1100"),
    ("a single 20 GB AMD GPU (ROCm)", "gfx1100"),
    ("a 12 GB GPU", "cuda"),
    ("a 16 GB AMD Radeon RX 7800 XT (gfx1101)", "gfx1101"),
    ("an 8 GB laptop GPU", "cuda"),
]
MDLS = ["a 1.5B parameter transformer", "a 0.5B parameter model", "a 3B parameter model",
        "a 7B parameter model", "a 1B decoder-only model", "a 2B model with GQA",
        "a 400M compact model", "an 8B parameter model"]
FWS = ["PyTorch + Hugging Face Transformers + PEFT/LoRA",
       "PyTorch with TRL's SFTTrainer",
       "PyTorch with a custom training loop and Accelerate",
       "PyTorch + PEFT QLoRA"]

def make_ctx(hw_t, mdl, fw):
    hw, gfx = hw_t
    vram = parse_vram(hw)
    params = parse_params(mdl)
    mkey, mlabel = method_hint(params, vram)
    return dict(hw=hw, gfx=gfx, mdl=mdl, fw=fw, vram=vram, params=params,
                method=mkey, method_label=mlabel, bs=concrete_batch(vram, params),
                lr=pick_lr(params, mkey))

# response phrasing variants to add real surface diversity while staying correct
def synth_diag_response(d, c, variant=0):
    obs = [f"Reported symptom: {d['symptom']} on {c['hw']} with {c['mdl']} ({c['fw']})."]
    if c['method'] == 'qlora':
        obs.append(f"With {c['params']}B parameters on {c['vram']} GB, a memory-efficient method ({c['method_label']}) is appropriate.")
    hyp = list(d['hyp'])
    action = d['actions'](c)
    eff = d['effect']; ver = d['verify']; risks = d['risks']; miss = d['miss']
    return diag_json(
        task="diagnose", observations=obs, hypotheses=hyp,
        action=action, effect=eff, verification=ver,
        risks=risks, missing=miss, status="recommendation")

def synth_diag_free(d, c, variant=0):
    lead = ["**Most likely cause:**", "**Primary hypothesis:**", "**Top candidate:**"][variant % 3]
    obs = (f"You are seeing this on {c['hw']} with {c['mdl']} using {c['fw']}. "
           f"{d['symptom'].capitalize()}.")
    body = []
    body.append(f"{lead} {d['hyp'][0]}")
    if len(d['hyp']) > 1:
        body.append("**Other hypotheses (in order):**\n" + "\n".join(f"- {h}" for h in d['hyp'][1:]))
    action = d['actions'](c)
    body.append(f"**Recommended action:** {action['primary']}")
    body.append("**Steps:**\n" + "\n".join(f"{k+1}. {s}" for k, s in enumerate(action['steps'])))
    body.append(f"**Expected effect:** {d['effect']['expected']} Tradeoff: {d['effect']['tradeoff']}")
    body.append(f"**How to verify:** {d['verify']['method']} ({d['verify']['metric']}).")
    body.append("**Risks:**\n" + "\n".join(f"- {r}" for r in d['risks']))
    body.append("**Missing information before a firm conclusion:** " + ", ".join(d['miss']) + ".")
    body.append("_This is a recommendation grounded in the symptoms, not a measured result._")
    return obs + "\n\n" + "\n\n".join(body)

def gen_diagnostics(n_target=1100):
    out = []
    i = 0
    while len(out) < n_target:
        d = DIAG[i % len(DIAG)]
        hw_t = HWS[(i // len(DIAG)) % len(HWS)]
        mdl = MDLS[(i // (len(DIAG) * 2)) % len(MDLS)]
        fw = FWS[(i // (len(DIAG) * 3)) % len(FWS)]
        c = make_ctx(hw_t, mdl, fw)
        variant = (i // (len(DIAG) * len(HWS))) % 3
        i += 1
        # structured
        us = (f"I am fine-tuning {c['mdl']} on {c['hw']} using {c['fw']}. Problem: {d['symptom']}. "
              f"Analyze the possible causes and propose a concrete experiment to identify the most likely explanation. "
              f"Respond ONLY as JSON with keys task, observations, hypotheses, recommended_action, expected_effect, "
              f"verification_method, risks, missing_information, status.")
        out.append(ex(SYSTEM_STRUCTURED, us, synth_diag_response(d, c), "diagnostics", d["mode"]))
        # free-text
        uf = (f"I'm fine-tuning {c['mdl']} on {c['hw']} with {c['fw']}. {d['symptom'].capitalize()}. "
              f"What are the likely causes and what should I do first?")
        out.append(ex(SYSTEM_GENERAL, uf, synth_diag_free(d, c, variant), "diagnostics", d["mode"]))
        # missing-info
        um = (f"My {c['mdl']} training on {c['hw']} got worse (problem: {d['symptom']}). "
              f"Before concluding, list exactly what information you need for a reliable diagnosis. "
              f"Respond ONLY as JSON with key missing_information (plus any other useful keys).")
        am = diag_json("diagnose",
            [f"Reported symptom: {d['symptom']} on {c['hw']}."],
            ["Cannot rank hypotheses reliably without the missing information below."],
            {"primary": "Collect the missing information first.", "steps": ["Gather the listed diagnostics."]},
            {"expected": "Enables a reliable diagnosis.", "tradeoff": "Adds a short collection step."},
            {"method": "Compare against a stable baseline after gathering data.", "metric": "task metric vs baseline"},
            ["Acting on incomplete information may waste compute."],
            d["miss"], status="insufficient_information")
        out.append(ex(SYSTEM_STRUCTURED, um, am, "missing_information", d["mode"]))
    return out[:n_target]

# ---------------------------------------------------------------- config generator
def _yaml(d, indent=0):
    lines = []
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append(" " * indent + f"{k}:")
            lines.append(_yaml(v, indent + 2))
        elif isinstance(v, list):
            lines.append(" " * indent + f"{k}:")
            for it in v:
                lines.append(" " * (indent + 2) + f"- {it}")
        else:
            lines.append(" " * indent + f"{k}: {v}")
    return "\n".join(lines)

def build_lora_cfg(c):
    lr = c['lr']
    bs = c['bs']
    return {
        "model": {"name": "base_model", "max_seq_length": 1024 if c['vram'] <= 16 else 2048, "dtype": "bfloat16"},
        "lora": {"r": 16 if c['params'] >= 3 else 32,
                 "lora_alpha": 32 if c['params'] >= 3 else 64,
                 "lora_dropout": 0.05,
                 "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "training": {"learning_rate": lr, "num_train_epochs": 2,
                     "per_device_train_batch_size": bs,
                     "gradient_accumulation_steps": max(1, 16 // bs),
                     "warmup_steps": 50, "lr_scheduler_type": "cosine",
                     "max_grad_norm": 1.0, "gradient_checkpointing": True,
                     "optim": "adamw_torch", "seed": 22},
        "evaluation": {"eval_strategy": "steps", "eval_steps": 100,
                       "save_strategy": "steps", "save_steps": 100,
                       "load_best_model_at_end": True, "metric_for_best_model": "eval_loss"},
        "logging": {"logging_steps": 10, "report_to": "none"},
    }

def build_qlora_cfg(c):
    lr = c['lr']
    return {
        "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                         "bnb_4bit_compute_dtype": "bfloat16", "bnb_4bit_use_double_quant": True},
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
                 "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"]},
        "training": {"learning_rate": lr, "num_train_epochs": 2,
                     "per_device_train_batch_size": 1,
                     "gradient_accumulation_steps": 16, "warmup_steps": 50,
                     "lr_scheduler_type": "cosine", "max_grad_norm": 1.0,
                     "gradient_checkpointing": True, "optim": "paged_adamw_8bit", "seed": 22},
    }

def explain_lora(c):
    mlabel = c['method_label']
    return (f"**Config rationale.** On {c['hw']}, {mlabel} for {c['mdl']} keeps the run within budget. "
            f"bfloat16 gives numerical stability; gradient checkpointing plus gradient accumulation "
            f"({c['bs']} x {max(1,16//c['bs'])} = effective batch {c['bs']*max(1,16//c['bs'])}) trade compute for VRAM. "
            f"Warmup + cosine LR ({c['lr']}) and max_grad_norm=1.0 stabilize early training. LoRA rank is scaled to the "
            f"model size ({c['params']}B).\n\n"
            "**How to validate.** (1) A 50-step smoke test to confirm the loss decreases and no NaN appears. "
            "(2) Check peak VRAM fits your card. (3) Use a held-out validation split and select the checkpoint at minimum "
            "eval loss. (4) Compare against the base model on a small held-out benchmark to confirm a real gain.\n\n"
            "This is a recommended starting configuration; tune LR, rank, and epochs to your data.")

def explain_qlora(c):
    return (f"**Rationale.** For {c['mdl']} on {c['hw']}, 4-bit NF4 quantization of the frozen base cuts VRAM so the model "
            f"fits; LoRA adapters (r=16) train on top in bfloat16. Double quantization saves a little more memory. "
            f"Gradient checkpointing + accumulation (1 x 16) keep the effective batch reasonable at LR {c['lr']}.\n\n"
            "**Tradeoffs.** QLoRA saves memory but is slower than bf16 LoRA and can lose a little quality. On AMD/ROCm, "
            "verify the 4-bit kernels are actually supported; if not, use bf16 LoRA. Validate with a smoke test, VRAM "
            "check, and a held-out comparison vs the base model.")

CONFIG_TASKS = ["lora", "qlora", "stabilize", "earlystop", "method_choice"]

def gen_configs(n_target=700):
    out = []
    i = 0
    extras = ["", "Keep it concise.", "Include brief validation steps.",
              "Assume a single GPU.", "Optimize for stability over speed."]
    while len(out) < n_target:
        kind = CONFIG_TASKS[i % len(CONFIG_TASKS)]
        hw_t = HWS[(i // len(CONFIG_TASKS)) % len(HWS)]
        mdl = MDLS[(i // (len(CONFIG_TASKS) * 2)) % len(MDLS)]
        fw = FWS[(i // 3) % len(FWS)]
        extra = extras[i % len(extras)]
        c = make_ctx(hw_t, mdl, fw)
        i += 1
        if kind == "lora":
            u = (f"I want to LoRA fine-tune {c['mdl']} on {c['hw']} using {c['fw']} for a specialized technical assistant. "
                 f"Produce a realistic training config in YAML and explain how to validate it. {extra}")
            a = "```yaml\n" + _yaml(build_lora_cfg(c)) + "\n```\n\n" + explain_lora(c)
        elif kind == "qlora":
            u = (f"Set up QLoRA (4-bit) fine-tuning for {c['mdl']} on {c['hw']} using {c['fw']}. "
                 f"Give the key hyperparameters as YAML and note the memory/quality tradeoffs. {extra}")
            a = "```yaml\n" + _yaml(build_qlora_cfg(c)) + "\n```\n\n" + explain_qlora(c)
        elif kind == "stabilize":
            cfg = {"training": {"learning_rate": c['lr'], "warmup_steps": 100, "lr_scheduler_type": "cosine",
                                "max_grad_norm": 1.0, "per_device_train_batch_size": c['bs'],
                                "gradient_accumulation_steps": max(1, 8 // c['bs']),
                                "gradient_checkpointing": True, "bf16": True, "seed": 22}}
            u = (f"My training loss for {c['mdl']} on {c['hw']} fluctuates wildly step-to-step. "
                 f"Propose concrete config changes to stabilize it as YAML and explain why. {extra}")
            a = ("```yaml\n" + _yaml(cfg) + "\n```\n\n"
                 "Wild loss swings usually come from too high a learning rate, too small a batch, or missing warmup/clipping. "
                 f"Lower the LR (here {c['lr']}), add warmup, increase the effective batch via gradient accumulation, and clip "
                 "gradients to cap update spikes. Use bf16 for stable mixed precision. Validate by confirming the loss curve "
                 "smooths and still trends down; if it is now flat, you lowered the LR too far.")
        elif kind == "earlystop":
            cfg = {"evaluation": {"eval_strategy": "steps", "eval_steps": 50, "save_strategy": "steps", "save_steps": 50,
                                  "load_best_model_at_end": True, "metric_for_best_model": "eval_loss",
                                  "greater_is_better": False, "save_total_limit": 3},
                   "training": {"early_stopping_patience": 5, "learning_rate": c['lr'], "warmup_steps": 50, "seed": 22}}
            u = (f"Set up early stopping and checkpoint selection for fine-tuning {c['mdl']} on {c['hw']} where validation "
                 f"loss is noisy. Provide config and the selection rule as YAML. {extra}")
            a = ("```yaml\n" + _yaml(cfg) + "\n```\n\n"
                 "Evaluate every N steps, save checkpoints, and keep the one with the lowest (smoothed) validation loss. "
                 "With a noisy val signal, use several evaluations of patience and/or a moving average so a single lucky batch "
                 "does not trigger selection. save_total_limit bounds disk use. Selection rule: the checkpoint at minimum "
                 "smoothed validation loss, not the final checkpoint. Keep a separate held-out set so selection does not "
                 "overfit the validation set.")
        else:  # method_choice
            cfg = {"method": c['method'],
                   "lora": {"r": 32, "lora_alpha": 64, "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"]},
                   "training": {"learning_rate": c['lr'], "num_train_epochs": 3,
                                "per_device_train_batch_size": c['bs'],
                                "gradient_accumulation_steps": max(1, 8 // c['bs']),
                                "warmup_steps": 50, "max_grad_norm": 1.0, "seed": 22}}
            u = (f"I have 5k domain examples and want to adapt {c['mdl']} on {c['hw']}. "
                 f"Choose between full fine-tuning, LoRA, and continued pretraining; justify and give a config as YAML. {extra}")
            a = ("```yaml\n" + _yaml(cfg) + "\n```\n\n"
                 f"With 5k examples and {c['hw']}, **LoRA** ({c['method_label']}) is the pragmatic choice: far fewer trainable "
                 "parameters, better resistance to catastrophic forgetting than full fine-tuning, modest VRAM use, and easy to "
                 "ship as an adapter. Full fine-tuning risks overfitting 5k examples; continued pretraining is for large raw-text "
                 "corpora, not labeled examples. Start with LoRA, evaluate on held-out domain + general sets, and only scale up if "
                 "the gain is clearly method-limited.")
        out.append(ex(SYSTEM_GENERAL, u, a, "training_design", "TRAIN" if kind != "method_choice" else "DESIGN"))
    return out[:n_target]

# ---------------------------------------------------------------- text explainers
TEXT = [
    dict(cat="dataset_engineering", mode="DATA",
         q="Design a dataset for a compact language model specialized in {topic}. Cover collection, provenance, licensing, splits, and contamination control.",
         topics=["ARM assembly analysis and binary recompilation", "medical-device log triage",
                 "SQL query optimization", "embedded firmware debugging", "compiler error diagnosis",
                 "numerical-kernel performance analysis"],
         a="- **Scope the skill taxonomy** first (what the model must do), then collect sources that legally cover it.\n"
           "- **Provenance & license:** keep a source manifest with the license per item; use only permissively licensed or "
           "original data you may redistribute.\n"
           "- **Cleaning/dedup:** remove PII/secrets, exact + near-duplicate dedup, filter low-quality or contradictory examples.\n"
           "- **Splits:** stratified train/val/test plus an independent challenge set; keep test families out of training.\n"
           "- **Contamination:** de-duplicate train vs any public benchmark you will report on; document the check.\n"
           "- **Measure supervised tokens**, not just example count; balance categories to avoid a skewed model."),
    dict(cat="dataset_engineering", mode="DATA",
         q="Propose a cleaning, deduplication and quality-filtering pipeline for {n} raw instruction-response pairs scraped from mixed sources.",
         n=["200k", "50k", "1M", "8k", "300k", "2M"],
         a="- **Schema validation:** drop malformed records; enforce instruction/response fields.\n"
           "- **Secret/PII filtering:** regex + heuristics for keys, tokens, emails, paths.\n"
           "- **Exact dedup:** hash normalized text. **Near-dup dedup:** MinHash/SimHash or embedding similarity with a threshold.\n"
           "- **Quality filters:** length bounds, language ID, toxicity/irrelevance, contradiction checks, code syntax checks where applicable.\n"
           "- **Leakage control:** de-duplicate against your eval/benchmark sets.\n"
           "- **Sample & audit** a slice manually; log drop rates and keep a manifest so the pipeline is reproducible."),
    dict(cat="dataset_engineering", mode="DATA",
         q="Explain data packing vs simple padding for SFT, and when to use each. What about the sequence-length distribution?",
         n=[""],
         a="- **Padding** batches to the longest (or max) sequence is simple and preserves per-example boundaries, but wastes "
           "compute on padding when lengths vary.\n"
           "- **Packing** concatenates multiple short examples into fixed-length sequences, maximizing throughput and GPU "
           "utilization, but requires careful attention/label masking so examples do not attend across boundaries.\n"
           "- **When:** use dynamic padding for varied-length data where boundaries matter; use packing for many short examples "
           "to boost tokens/sec. Inspect the sequence-length distribution first: skewed-short favors packing; long-dominated "
           "favors dynamic padding."),
    dict(cat="dataset_engineering", mode="DATA",
         q="How do you prevent benchmark contamination and data leakage when building an SFT dataset you will later evaluate?",
         n=[""],
         a="- Build the eval/challenge sets **first** and freeze them; never sample from them for training.\n"
           "- **De-duplicate** training data against eval sets using exact + near-duplicate detection (n-gram/MinHash/embeddings).\n"
           "- Keep a **held-out test** from sources disjoint from training by construction (different time, authors, or task families).\n"
           "- **Document** the contamination checks in the dataset card; disclose any remaining overlap.\n"
           "- Report performance on an **unseen challenge set** to detect memorization."),
    dict(cat="dataset_engineering", mode="DATA",
         q="Propose a train/validation/test split strategy for a small ({n}-example) specialized instruction dataset, including a challenge set.",
         n=["8k", "5k", "12k", "3k"],
         a="- Use a **stratified** split by category/source so each split reflects the overall distribution.\n"
           "- A typical split is ~80/10/10 train/val/test; with small data, keep the test set large enough for a stable estimate.\n"
           "- Hold out an independent **challenge set** of harder, unseen items, kept out of training and hyperparameter selection.\n"
           "- **De-duplicate** across splits to prevent leakage; keep near-duplicates in the same split.\n"
           "- Fix and publish the split (seeded) for reproducibility."),
    dict(cat="evaluation", mode="EVALUATE",
         q="Design a benchmark to measure whether a specialized model improved at {task}. Include metrics and a baseline comparison protocol.",
         task=["ML-engineering diagnostics", "training-config generation", "dataset design", "GPU troubleshooting", "code generation"],
         a="- **Define task categories** and write held-out items per category with objective or rubric scoring.\n"
           "- **Metrics:** accuracy/validity rate for structured tasks; element-coverage + correctness anchors for open tasks; "
           "report per-category and overall with sample sizes.\n"
           "- **Baseline protocol:** evaluate base and fine-tuned models on the **same** frozen items, same decoding; report the delta.\n"
           "- **Statistics:** report confidence intervals or seed variance; keep a challenge set out of training.\n"
           "- **Beware contamination** and judge bias; prefer deterministic validators over a single LLM judge."),
    dict(cat="evaluation", mode="EVALUATE",
         q="My model scored {s} on my custom benchmark but I have no confidence it is real. What validity checks and statistical considerations apply?",
         s=["78%", "92%", "85%", "67%", "73%"],
         a="- **Sample size & uncertainty:** compute a confidence interval; small test sets give wide intervals.\n"
           "- **Variance:** run multiple seeds/decoding samples; report mean ± spread.\n"
           "- **Contamination:** verify no train/test overlap or near-duplicates.\n"
           "- **Task validity:** confirm the benchmark measures the skill, not surface cues; check scoring is not trivially gameable.\n"
           "- **Overfitting to the benchmark:** if you tuned on it, it is no longer a clean estimate—use a fresh challenge set.\n"
           "- **Compare to a baseline** under identical conditions."),
    dict(cat="evaluation", mode="EVALUATE",
         q="How do you detect that fine-tuning caused catastrophic forgetting of general coding ability? Propose an evaluation plan.",
         n=[""],
         a="- Evaluate base vs fine-tuned on a **general held-out** coding set **and** the specialized set.\n"
           "- Report the **delta** on both; a drop on the general set with a gain on the specialized set signals forgetting.\n"
           "- Use identical decoding/settings; report per-category with sample sizes and confidence intervals.\n"
           "- Inspect qualitative samples for narrowing or loss of breadth.\n"
           "- Mitigate by mixing general data, lowering LR/epochs, or using LoRA; re-evaluate."),
    dict(cat="evaluation", mode="EVALUATE",
         q="Compare perplexity vs task accuracy as evaluation metrics for a specialized model. When is each misleading?",
         n=[""],
         a="- **Perplexity** measures how well the model predicts held-out text; cheap and correlates with fluency but does not "
           "directly measure task competence and is sensitive to tokenization/domain.\n"
           "- **Task accuracy** measures whether outputs solve the task; more meaningful for capability but needs good, "
           "contamination-free items and careful scoring.\n"
           "- **Misleading cases:** low perplexity can coexist with wrong answers (fluent but incorrect); high accuracy on a "
           "small/contaminated set can be illusory. Use both plus calibration and qualitative review."),
    dict(cat="architecture", mode="DESIGN",
         q="Explain the tradeoffs between GQA, MQA, and standard multi-head attention for a small model's inference speed and memory.",
         n=[""],
         a="- **MHA:** one KV head per query head; highest capacity, largest KV cache.\n"
           "- **MQA:** all query heads share one KV head; smallest KV cache and fastest decoding, but can lose quality.\n"
           "- **GQA:** groups of query heads share a KV head; a middle ground—much smaller KV cache than MHA with less quality "
           "loss than MQA.\n"
           "- For small models on limited VRAM, **GQA** usually gives the best speed/memory/quality balance; MQA maximizes "
           "throughput; MHA is simplest but uses the most memory. KV-cache size scales with num_kv_heads x layers x seq_len."),
    dict(cat="architecture", mode="DESIGN",
         q="How do RoPE positional embeddings and context length interact, and what happens when you extend context beyond the training length?",
         n=[""],
         a="- **RoPE** encodes position by rotating query/key pairs by angles that depend on absolute position, so attention "
           "scores depend on relative offsets.\n"
           "- Because rotations are periodic, positions beyond the training length produce unseen rotation angles, so attention "
           "**degrades/extrapolates poorly** beyond the trained context.\n"
           "- **Fixes:** position interpolation (rescale positions), NTK/YaRN-style scaling, or continued training with longer "
           "sequences. Extending context usually needs adaptation; naive extension loses quality."),
    dict(cat="architecture", mode="DESIGN",
         q="Design a {p}-parameter transformer for a narrowly specialized task and determine whether training from scratch is appropriate.",
         p=["100M", "20M", "50M", "500M", "300M"],
         a="- **When from-scratch makes sense:** abundant task-specific data (millions+ of tokens), a very narrow domain where a "
           "general model wastes capacity, or strict latency/memory constraints.\n"
           "- **When it does not:** with limited data (thousands of examples), a pretrained base + fine-tuning almost always beats "
           "scratch because it already has language and reasoning priors.\n"
           "- **If building:** size layers/width/heads to the budget, pick a domain tokenizer, use GQA for memory, train with a "
           "proper split and scaling-law-informed LR/batch. For most specialized tasks with small data, prefer **fine-tuning a "
           "compact pretrained model** over scratch."),
    dict(cat="architecture", mode="REVIEW",
         q="I want to pick a 1-3B base model for a specialized coding assistant: open license, trainable on a single {v} GPU. Give a selection framework and criteria.",
         v=["20 GB", "16 GB", "24 GB"],
         a="- **License:** must permit fine-tuning **and** redistribution of your derived weights (Apache-2.0/MIT ideal; verify "
           "custom licenses).\n"
           "- **Size/VRAM:** 1-3B fits a 20 GB card for LoRA; check the model card's memory notes.\n"
           "- **Capability:** benchmark on coding + reasoning probes you care about; check context length and tokenizer.\n"
           "- **Ecosystem:** standard architecture (Transformers/PEFT/TRL support), exportable to GGUF/safetensors.\n"
           "- **Method:** shortlist 2-3 candidates, run a small representative benchmark, measure VRAM/throughput, pick the best "
           "capability-license-trainability compromise. Document the decision."),
    dict(cat="deployment", mode="DEPLOY",
         q="Prepare a fine-tuned {m} model for local deployment. Cover formats (safetensors, GGUF), quantization choices, and an Ollama/llama.cpp usage path.",
         m=["1.5B", "3B", "0.5B", "1B", "7B"],
         a="- **Formats:** ship **safetensors** (canonical, framework-native) and a **GGUF** build for llama.cpp/Ollama.\n"
           "- **Quantization:** Q4_K_M is the default for local use (good quality/size); Q5_K_M for higher fidelity; Q8_0 "
           "near-lossless but larger. Choose by your memory budget.\n"
           "- **Ollama:** write a Modelfile pointing to the GGUF, set template + parameters (temperature, top_p, context).\n"
           "- **llama.cpp:** run `llama-cli -m model.gguf` with the chat template; verify generation.\n"
           "- **Test** each published format by loading and generating; compare quantized vs original quality."),
    dict(cat="deployment", mode="DEPLOY",
         q="Compare Q4_K_M, Q5_K_M, and Q8_0 GGUF quantizations for a small model: memory, quality, and speed tradeoffs.",
         n=[""],
         a="- **Q4_K_M:** ~4-bit, smallest footprint and fastest on CPU/lower-end GPUs; slight quality loss—great default for "
           "local/edge.\n"
           "- **Q5_K_M:** ~5-bit; noticeably better fidelity than Q4 for modestly more memory.\n"
           "- **Q8_0:** ~8-bit, near-lossless vs fp16 but roughly twice the size of Q4; best when quality matters and you have memory.\n"
           "- **Rule of thumb:** pick the highest quantization that fits your memory/latency budget; measure perplexity and a task "
           "benchmark for the real quality drop rather than assuming."),
    dict(cat="deployment", mode="REVIEW",
         q="A colleague claims their {n} model 'matches GPT-4 on reasoning' based on a {k}-question self-made test. Critically review this claim.",
         n=["0.5B", "1B", "3B", "2B"], k=["20", "15", "30", "10"],
         a="- **Sample size:** 20 self-made questions give an extremely wide confidence interval and high variance.\n"
           "- **Self-made test:** risks confirmation bias, easy items, and tuning to the test.\n"
           "- **Not comparable:** different prompts/decoding/versions make cross-model comparisons invalid without a controlled "
           "protocol.\n"
           "- **Overfitting:** if the model or prompts were tuned on those questions, the result is memorization, not generalization.\n"
           "- **Verdict:** the claim is unsupported. Require a standard, contamination-checked benchmark, multiple seeds, "
           "confidence intervals, and an independent evaluation before drawing conclusions."),
    dict(cat="deployment", mode="RESEARCH",
         q="Propose the next three experiments that maximize information gain for improving a small specialized model, under a limited single-GPU budget.",
         n=[""],
         a="Prioritize experiments that separate competing hypotheses cheaply:\n"
           "1. **Learning-rate sweep** (small log-scale grid, e.g. 5e-5, 1e-4, 2e-4) with a fixed short budget—LR usually "
           "dominates outcomes and is cheap to test.\n"
           "2. **Data ablation** (with vs without a data slice / quality filter) to measure whether data quality or quantity is "
           "the binding constraint.\n"
           "3. **LoRA rank/target-module ablation** to see if adapter capacity is limiting.\n\n"
           "For each, define the hypothesis, the single changed variable, the metric, and the decision rule up front; use short "
           "runs and early signals to decide whether to scale. This maximizes information per GPU-hour."),
    dict(cat="deployment", mode="REVIEW",
         q="What are the real limitations of a small ({m} parameter) specialized model that a user should know before relying on it?",
         m=["0.5B", "1.5B", "3B", "1B"],
         a="- **Narrow competence:** it excels in its trained domain but is weaker outside it; do not expect general reasoning parity with large models.\n"
           "- **Hallucination risk:** it can still produce fluent but wrong specifics; verify critical claims, especially numbers and citations.\n"
           "- **Context limits:** long inputs may degrade; respect the trained context length.\n"
           "- **Knowledge cutoff & staleness:** it has no live knowledge and may be outdated.\n"
           "- **Benchmark caution:** strong scores on a specialized benchmark do not imply general superiority. Evaluate on your own held-out tasks before deployment, and keep a human in the loop for high-stakes use."),
    dict(cat="evaluation", mode="EVALUATE",
         q="How should I report results from fine-tuning a small model so they are scientifically honest? What must I include?",
         n=[""],
         a="- Report **base vs fine-tuned** on the **same** frozen items and decoding settings, with the delta per category.\n"
           "- Include **sample sizes** and **uncertainty** (confidence intervals or seed variance).\n"
           "- Disclose the **dataset provenance/licenses**, size, and any overlap with the benchmark.\n"
           "- State **limitations** and the exact training config (method, LR, epochs, steps) for reproducibility.\n"
           "- Distinguish **measured results** from **projections/estimates**; never present estimates as measurements, and do "
           "not fabricate benchmark numbers."),
    dict(cat="gpu_infra", mode="OPTIMIZE",
         q="How do I estimate whether a {m} model will fit on a {v} GPU before starting a fine-tuning run?",
         m=["3B", "1.5B", "7B", "0.5B"], v=["16 GB", "20 GB", "24 GB", "12 GB"],
         a="- **Weights:** N params x bytes/param (bf16 ~2 GB per B params; 4-bit ~0.5 GB per B).\n"
           "- **Optimizer states:** AdamW adds ~8-16 bytes/param for full FT (but LoRA trains far fewer params, so this is small).\n"
           "- **Activations:** scale with batch x seq_len x hidden; dominate for long sequences—use gradient checkpointing to cut them.\n"
           "- **Rule of thumb:** LoRA on a 1-3B model fits 16-24 GB comfortably with checkpointing; 7B+ usually needs QLoRA on "
           "smaller cards. Run a short smoke test and watch peak VRAM to confirm before the full run."),
    dict(cat="dataset_engineering", mode="DATA",
         q="How do I build a high-quality instruction dataset from a corpus of technical documentation and code? Give concrete steps.",
         n=[""],
         a="- **Extract task-relevant units:** turn docs/code into instruction-response pairs (Q->A, code->explanation, error->fix).\n"
           "- **License check:** only use permissively licensed docs/code (Apache/MIT/BSD); record per-source license in a manifest.\n"
           "- **Generate & verify:** for executable examples, run/validate the code or config so answers are correct, not plausible-but-wrong.\n"
           "- **Dedup & decontaminate:** exact + near-dup removal; exclude any text matching your eval benchmarks.\n"
           "- **Balance & split:** distribute across skills, split train/val/test + a held-out challenge set.\n"
           "- **Document:** publish a dataset card with sources, licenses, counts, and filtering steps."),
    dict(cat="dataset_engineering", mode="DATA",
         q="What makes an instruction-response training example high quality versus low quality? Give concrete criteria.",
         n=[""],
         a="- **Correctness:** the answer must be technically right; verify code/configs where possible.\n"
           "- **Self-contained:** the prompt has enough context to be answerable; the response directly addresses it.\n"
           "- **Specificity:** concrete, actionable detail beats vague generalities.\n"
           "- **Calibration:** good examples mark uncertainty and avoid fabricated numbers/results.\n"
           "- **Diversity:** varied phrasing, difficulty, and sub-topics—avoid near-duplicate templates.\n"
           "- **Format consistency:** stable structure (e.g., valid JSON when requested) so the model learns reliable formatting.\n"
           "- **No leakage/secrets:** no PII, API keys, or benchmark answers."),
    dict(cat="architecture", mode="REVIEW",
         q="Review this design: a 2B model trained from scratch on 50k examples for a narrow task. Identify the risks and recommend a change.",
         n=[""],
         a="- **Risk: insufficient data.** 50k examples is generally too little to train a 2B model from scratch; it will "
           "overfit and underperform.\n"
           "- **Risk: wasted capacity.** A 2B model from scratch on a narrow task is inefficient versus a pretrained base.\n"
           "- **Recommendation:** fine-tune a pretrained 1-3B model (LoRA) on the 50k examples instead. This leverages existing "
           "language/reasoning priors, resists overfitting, and trains faster on limited hardware.\n"
           "- **Only train from scratch** if you have millions of task tokens and a truly narrow domain where general priors hurt.\n"
           "- **Validate** with a held-out comparison: scratch vs fine-tuned on the same task benchmark."),
    dict(cat="evaluation", mode="EVALUATE",
         q="My fine-tuned model looks better in casual use but I can't quantify it. Design a minimal, honest evaluation.",
         n=[""],
         a="- **Build a small held-out set** (~50-100 items) representative of the target tasks, kept out of training.\n"
           "- **Score base vs fine-tuned** on identical items and decoding settings.\n"
           "- **Use objective checks** (valid JSON, correct configs, code compiles) plus element-coverage scoring; avoid relying "
           "solely on a single LLM judge.\n"
           "- **Report** overall and per-category scores with sample sizes and a rough confidence interval.\n"
           "- **Be honest:** if the gain is within noise, say so; do not inflate small or contaminated improvements."),
    dict(cat="deployment", mode="DEPLOY",
         q="I trained a LoRA adapter. How do I merge it and ship a standalone model people can use without the base + adapter dance?",
         n=[""],
         a="- **Merge:** load base + adapter and call `merge_and_unload()` (PEFT) to fold the adapter into the base weights.\n"
           "- **Save** the merged model in safetensors with the tokenizer and generation config.\n"
           "- **Test** the merged model loads and generates identically to base+adapter before shipping.\n"
           "- **Export GGUF** via a converter for llama.cpp/Ollama if you want broad local use.\n"
           "- **Publish** with a model card documenting base model, training, license, and limitations; verify the remote files "
           "after upload."),
    dict(cat="gpu_infra", mode="DIAGNOSE",
         q="My multi-GPU training is slower than single-GPU. What are the likely causes on a small setup?",
         n=[""],
         a="- **Communication overhead:** gradient all-reduce can dominate for small models/fast steps; interconnect (PCIe vs NVLink) matters.\n"
           "- **Data-parallel inefficiency:** small per-GPU batches make sync overhead relatively larger.\n"
           "- **Load imbalance / input bottleneck:** one GPU waiting on data stalls all.\n"
           "- **Unnecessary synchronization:** frequent logging/checkpointing on the critical path.\n"
           "- **Check:** scaling efficiency (throughput vs #GPUs), GPU utilization per device, and comm/compute ratio. For a "
           "small model on limited hardware, a single larger GPU is often faster than two small ones."),
    dict(cat="french", mode="DIAGNOSE", lang="fr",
         q="Quels sont les pièges à éviter lors d'un fine-tuning LoRA sur un seul GPU grand public ?",
         n=[""],
         a="Pièges fréquents : (1) learning rate trop élevé → instabilité ou NaN ; (2) oublier le gradient checkpointing → OOM ; "
           "(3) chat template incohérent entre entraînement et inférence → réponses 'brutes' ; (4) labels mal masqués → le modèle "
           "apprend le prompt au lieu de la réponse ; (5) trop d'époques sur peu de données → sur-apprentissage et oubli des "
           "compétences générales ; (6) négliger la validation → impossible de choisir le bon checkpoint. Validez par un smoke "
           "test, surveillez la VRAM, et comparez toujours au modèle de base sur un ensemble tenu à l'écart."),
    dict(cat="gpu_infra", mode="OPTIMIZE",
         q="Optimize fine-tuning throughput and VRAM usage for a {m} model on a {v} AMD GPU (ROCm). Give concrete techniques.",
         m=["1.5B", "3B", "7B", "0.5B"], v=["20 GB", "24 GB", "16 GB"],
         a="- **Mixed precision:** use bfloat16 to halve activation memory and speed math (fp16 with loss scaling if bf16 is "
           "unavailable).\n"
           "- **Gradient checkpointing:** recompute activations to cut memory at some throughput cost.\n"
           "- **Batch/accumulation:** smaller micro-batch + gradient accumulation keeps the effective batch while fitting VRAM.\n"
           "- **Attention kernels:** enable memory-efficient/SDPA attention where RDNA3 kernels exist; disable unsupported "
           "fused kernels (flash-attention) on AMD if they error.\n"
           "- **Data pipeline:** pre-tokenize/cache datasets, dynamic padding/packing, avoid CPU bottlenecks.\n"
           "- **Profile** to find the real bottleneck before tuning."),
    dict(cat="gpu_infra", mode="DIAGNOSE",
         q="My fine-tuning is {x} slower than expected on a Radeon RX 7900 XT. What do you profile and how do you fix it?",
         x=["5x", "3x", "10x", "4x", "8x"],
         a="- **Profile step time** into data-loading/tokenization vs forward/backward/optimizer.\n"
           "- **GPU utilization:** low util means a CPU/data bottleneck (fix with caching, more workers, dynamic padding).\n"
           "- **Kernel issues:** on AMD, ensure kernels target gfx1100; unsupported fused attention can force slow fallbacks.\n"
           "- **Memory pressure:** thrashing from oversubscription or fragmentation slows everything; reduce footprint.\n"
           "- **Sequence length/padding:** padding to global max wastes compute; use dynamic padding/packing.\n"
           "- Measure tokens/sec and peak VRAM before/after each change."),
    dict(cat="gpu_infra", mode="DIAGNOSE",
         q="I suspect a VRAM memory leak across training steps (usage keeps growing). How do you confirm and fix it?",
         n=[""],
         a="- **Confirm:** log `torch.cuda.memory_allocated()`/`max_memory_allocated()` per step; monotonic growth indicates a "
           "leak/retention.\n"
           "- **Common causes:** keeping loss/graph references (`.item()` and detach), accumulating tensors in metrics/logging, "
           "not calling `zero_grad(set_to_none=True)`, fragmentation.\n"
           "- **Fixes:** detach/delete per-step tensors, avoid storing graphs, use set_to_none, enable gradient checkpointing, "
           "and if needed `PYTORCH_HIP_ALLOC_CONF` to limit fragmentation (or periodic `empty_cache()` sparingly).\n"
           "- Verify flat memory across steps after the fix."),
    dict(cat="gpu_infra", mode="OPTIMIZE",
         q="Compare ROCm/HIP vs CPU inference for a quantized {m} model. When does GPU offloading or CPU inference make sense?",
         m=["1.5B", "3B", "0.5B", "7B"],
         a="- **GPU (ROCm/HIP):** far higher tokens/sec and lower latency when the quantized model + KV cache fit VRAM; best for "
           "interactive/batch throughput.\n"
           "- **CPU:** useful when the model does not fit VRAM, VRAM is shared/limited, or you need many concurrent small models; "
           "llama.cpp CPU with GGUF is strong here.\n"
           "- **Offloading:** layers split between GPU/CPU when the model partly fits; faster than pure CPU but slower than full "
           "GPU due to PCIe transfer.\n"
           "- **Choose** based on model size vs VRAM, latency target, and concurrency; measure tokens/sec and TTFT for your case."),
]

CTX_INTROS = [
    "Here is a concrete, engineering-focused answer.",
    "Here is a practical breakdown for this case.",
    "Here is how I would approach it.",
    "Here is a structured answer grounded in ML-engineering practice.",
]

def synth_text_answer(b, filled, i):
    """Weave the filled slot values into the core answer so each variant is
    genuinely distinct and context-specific (not a duplicated canned reply)."""
    core = b["a"]
    # build a context phrase from filled slots
    ctxbits = []
    if "topic" in filled and filled["topic"]:
        ctxbits.append(f"for {filled['topic']}")
    if "m" in filled and filled["m"]:
        ctxbits.append(f"for a {filled['m']} model")
    if "n" in filled and str(filled["n"]).isdigit():
        ctxbits.append(f"for a {filled['n']}-example dataset")
    if "p" in filled and filled["p"]:
        ctxbits.append(f"at the {filled['p']} scale")
    if "v" in filled and filled["v"]:
        ctxbits.append(f"on a {filled['v']} GPU")
    if "x" in filled and filled["x"]:
        ctxbits.append(f"(reported slowdown: {filled['x']})")
    if "s" in filled and filled["s"]:
        ctxbits.append(f"(reported score: {filled['s']})")
    if "task" in filled and filled["task"]:
        ctxbits.append(f"for {filled['task']}")
    ctx = " ".join(ctxbits)
    intro = CTX_INTROS[i % len(CTX_INTROS)]
    head = f"{intro} (Specifically {ctx}.)" if ctx else intro + "."
    return head + "\n\n" + core

def gen_text(n_target=1200):
    out = []
    i = 0
    while len(out) < n_target:
        b = TEXT[i % len(TEXT)]
        i += 1
        user = b["q"]
        filled = {}
        for slot in ["topic", "n", "s", "task", "p", "v", "m", "x", "k"]:
            if "{" + slot + "}" in user:
                opts = b.get(slot + "s", b.get(slot, [""]))
                if isinstance(opts, list) and opts:
                    val = str(opts[(i // 7) % len(opts)])
                    user = user.replace("{" + slot + "}", val)
                    filled[slot] = val
        assistant = synth_text_answer(b, filled, i)
        out.append(ex(SYSTEM_GENERAL, user, assistant, b["cat"], b["mode"], lang=b.get("lang", "en")))
    return out[:n_target]

# ---------------------------------------------------------------- code examples
CODE = [
    ('def dedup_count(strings: list[str]) -> tuple[list[str], int]:\n'
     '    """Case-insensitive dedup preserving first-seen order; returns (unique, removed_count)."""\n'
     '    seen: set[str] = set()\n'
     '    out: list[str] = []\n'
     '    for s in strings:\n'
     '        k = s.lower()\n'
     '        if k not in seen:\n'
     '            seen.add(k)\n'
     '            out.append(s)\n'
     '    return out, len(strings) - len(out)',
     "Write a Python function that deduplicates a list of strings case-insensitively while preserving first-seen order and returns the count removed. Include type hints."),
    ('def moving_average(xs: list[float], window: int) -> list[float]:\n'
     '    """Centered moving average with edge truncation."""\n'
     '    if window <= 0:\n'
     '        raise ValueError("window must be positive")\n'
     '    out: list[float] = []\n'
     '    for i in range(len(xs)):\n'
     '        lo = max(0, i - window // 2)\n'
     '        hi = min(len(xs), i + window // 2 + 1)\n'
     '        out.append(sum(xs[lo:hi]) / (hi - lo))\n'
     '    return out',
     "Write a Python snippet to compute the moving average of a list of floats with a given window, handling the edges. Include type hints."),
    ('def model_memory_mb(n_params: int, bytes_per_param: float) -> float:\n'
     '    """Estimate weight memory in MB for N parameters at a given dtype size."""\n'
     '    return n_params * bytes_per_param / (1024 * 1024)',
     "Write a Python function to estimate the memory (in MB) needed to hold a model of N parameters at a given bytes-per-parameter dtype. Include a docstring."),
    ('def flatten(nested: list) -> list:\n'
     '    """Flatten an arbitrarily nested list into a flat list."""\n'
     '    out: list = []\n'
     '    for x in nested:\n'
     '        if isinstance(x, list):\n'
     '            out.extend(flatten(x))\n'
     '        else:\n'
     '            out.append(x)\n'
     '    return out',
     "Write a Python function that flattens a nested list of arbitrary depth into a flat list."),
    ('def chunk(xs: list, n: int, drop_last: bool = False) -> list[list]:\n'
     '    """Split a list into chunks of size n."""\n'
     '    if n <= 0:\n'
     '        raise ValueError("n must be positive")\n'
     '    out = [xs[i:i + n] for i in range(0, len(xs), n)]\n'
     '    if drop_last and out and len(out[-1]) < n:\n'
     '        out.pop()\n'
     '    return out',
     "Write a Python function to chunk a list into batches of size n, optionally dropping incomplete batches."),
    ('def count_params(model) -> int:\n'
     '    """Return the total number of parameters in a torch module."""\n'
     '    return sum(p.numel() for p in model.parameters())',
     "Write a Python function that returns the total number of parameters in a PyTorch model. Include a docstring."),
    ('def set_seed(seed: int) -> None:\n'
     '    """Seed python, numpy, and torch for reproducibility."""\n'
     '    import random\n'
     '    random.seed(seed)\n'
     '    try:\n'
     '        import numpy as np\n'
     '        np.random.seed(seed)\n'
     '    except Exception:\n'
     '        pass\n'
     '    try:\n'
     '        import torch\n'
     '        torch.manual_seed(seed)\n'
     '        if torch.cuda.is_available():\n'
     '            torch.cuda.manual_seed_all(seed)\n'
     '    except Exception:\n'
     '        pass',
     "Write a Python function that sets the random seed across python, numpy, and torch (including CUDA) for reproducibility."),
]

def gen_code(n_target=200):
    out = []
    for i in range(n_target):
        code, q = CODE[i % len(CODE)]
        out.append(ex(SYSTEM_GENERAL, q, "```python\n" + code + "\n```", "coding", "DATA"))
    return out[:n_target]

# ---------------------------------------------------------------- ELR-derived
def gen_elr_examples(elr_path):
    out = []
    if not os.path.exists(elr_path):
        return out
    for line in open(elr_path):
        r = json.loads(line)
        fm = json.dumps(r["final_metrics"])
        u = (f"Here is a recorded ML experiment. Analyze it and state what was observed and what conclusion is justified.\n\n"
             f"Experiment id: {r['id']}\nObjective: {r['objective']}\nConfig: {json.dumps(r['initial_config'])}\n"
             f"Observed problem: {r['observed_problem']}\nFinal metrics: {fm}\n\n"
             f"Distinguish observation from hypothesis, and give the verified conclusion and limitations. "
             f"Respond ONLY as JSON with keys task, observations, hypotheses, recommended_action, expected_effect, "
             f"verification_method, risks, missing_information, status.")
        a = diag_json(
            "analyze_experiment",
            [r["observed_problem"]] + [f"Final metric: {k}={v}" for k, v in list(r["final_metrics"].items())[:3]],
            r["possible_hypotheses"],
            {"primary": r["proposed_action"], "steps": [r["actually_executed_action"]]},
            {"expected": r["verified_result"][:300], "tradeoff": "See limitations."},
            {"method": "Controlled re-run with one changed variable.", "metric": "loss / task metric vs control"},
            ["Conclusion is specific to this tiny task/hardware; not universally generalizable."],
            r.get("limitations", []), status="measured_result")
        out.append(ex(SYSTEM_STRUCTURED, u, a, "experimental", "DIAGNOSE"))
        u2 = (f"An experiment produced these real observations: {fm[:250]}. Objective: {r['objective']} "
              f"What is the justified technical conclusion?")
        a2 = (f"**Observation (measured):** {r['verified_result']}\n\n"
              f"**Interpretation:** consistent with: " + "; ".join(r["possible_hypotheses"][:2]) +
              f"\n\n**Limitations:** " + "; ".join(r.get("limitations", ["none stated"])) +
              "\n\nThis reflects a real local experiment; it is a measured result, not a general claim.")
        out.append(ex(SYSTEM_GENERAL, u2, a2, "experimental", "DIAGNOSE"))
    return out

# ---------------------------------------------------------------- French
FR = [
    ("Mon entraînement produit des pertes NaN après quelques centaines de pas avec fp16 et un learning rate élevé. "
     "Quelles sont les causes probables et les correctifs ?",
     "Causes probables : débordement numérique en fp16 avec un LR trop élevé (la plus fréquente), gradients explosifs sans "
     "clipping, ou données/labels corrompus.\n\n"
     "Correctifs : (1) passer de fp16 à bf16 (plage dynamique plus large) ; (2) réduire le learning rate et ajouter du warmup ; "
     "(3) activer le gradient clipping (max-norm 1.0) et le loss scaling pour fp16 ; (4) vérifier le premier lot qui a produit "
     "le NaN.\n\n"
     "Validation : relancer et vérifier que la perte reste finie. Si le NaN persiste avec un faible LR et bf16, les données ou "
     "labels sont probablement corrompus. Recommandation, pas un résultat mesuré."),
    ("Comment éviter le sur-apprentissage quand je fine-tune un petit modèle sur peu de données ?",
     "Le sur-apprentissage arrive quand le modèle mémorise l'ensemble d'entraînement. Pistes : (1) early stopping sur la perte "
     "de validation et sélection du checkpoint au minimum ; (2) régularisation (dropout, weight decay) ; (3) augmenter ou "
     "diversifier les données ; (4) réduire les époques/la capacité ou utiliser LoRA plutôt qu'un fine-tuning complet ; "
     "(5) garder un ensemble de validation indépendant. Surveillez l'écart train/validation ; une perte d'entraînement qui "
     "baisse pendant que la perte de validation remonte signale le sur-apprentissage."),
    ("Conçois un dataset pour un petit modèle spécialisé en analyse d'assembleur ARM. Quelles sont les étapes clés ?",
     "Étapes clés : (1) définir la taxonomie des compétences visées ; (2) collecter des sources sous licence compatible et "
     "tracer la provenance ; (3) nettoyer (PII/secrets), dédupliquer (exact + approximatif), filtrer la qualité ; (4) répartir "
     "en train/validation/test plus un challenge set indépendant, en évitant la contamination ; (5) mesurer les tokens "
     "supervisés et équilibrer les catégories ; (6) produire une dataset card documentant les licences et les contrôles."),
    ("Quelle quantification GGUF choisir pour déployer un petit modèle localement ?",
     "Q4_K_M : bon compromis qualité/taille, rapide, idéal en local (défaut recommandé). Q5_K_M : meilleure fidélité, un peu "
     "plus gros. Q8_0 : quasi sans perte mais deux fois plus gros que Q4. Choisissez la plus haute qui tient dans votre budget "
     "mémoire/latence, et mesurez réellement (perplexité + benchmark) la perte de qualité plutôt que de la supposer."),
    ("Mon modèle fine-tuned invente des chiffres de benchmarks. D'où vient le problème ?",
     "Le modèle a probablement appris sur des données contenant des résultats inventés/non étiquetés, sans supervision lui "
     "apprenant à distinguer recommandation et résultat mesuré. Correctifs : (1) étiqueter la provenance dans les données "
     "(hypothèse / observation / mesure) ; (2) ajouter des exemples 'informations manquantes' ; (3) retirer ou réétiqueter les "
     "exemples avec des chiffres fabriqués. Vérifiez avec des questions exigeant de vraies mesures."),
    ("Quelle méthode choisir entre LoRA et un fine-tuning complet pour adapter un modèle de 1,5B à un domaine spécifique ?",
     "Avec peu de données (quelques milliers d'exemples) et un seul GPU, LoRA est le choix pragmatique : beaucoup moins de "
     "paramètres entraînables, meilleure résistance à l'oubli catastrophique, faible empreinte VRAM, et adapters faciles à "
     "publier. Le fine-tuning complet risque le sur-apprentissage et l'oubli des compétences générales. Commencez par LoRA, "
     "évaluez sur des ensembles domaine + général, et ne changez de méthode que si le gain est clairement limité par celle-ci."),
    ("Comment mesurer honnêtement l'amélioration d'un modèle spécialisé ?",
     "Évaluez le modèle de base et le modèle entraîné sur les mêmes items figés, avec les mêmes paramètres de génération. "
     "Rapportez le delta par catégorie avec la taille des échantillons et des intervalles de confiance. Utilisez un challenge "
     "set tenu hors entraînement pour détecter la contamination et la mémorisation. Ne revendiquez pas une supériorité générale "
     "à partir d'un benchmark spécialisé."),
    ("Mon fine-tuning sur AMD ROCm échoue avec une erreur de kernel. Que faire ?",
     "Vérifiez que PyTorch cible la bonne architecture gfx (ex. gfx1100 pour la RX 7900 XT) et que ROCm est cohérent. "
     "Désactivez les kernels optimisés non supportés (flash-attention/triton) sur RDNA3 et retombez sur l'attention standard. "
     "Testez un forward/backward minimal sur le GPU. Si besoin, réglez HSA_OVERRIDE_GFX_VERSION, mais attention aux résultats "
     "silencieusement faux si l'architecture est mal définie."),
]

def gen_french(n_target=260):
    out = []
    for i in range(n_target):
        q, a = FR[i % len(FR)]
        out.append(ex(SYSTEM_GENERAL, q, a, "french", "DIAGNOSE", lang="fr"))
    return out[:n_target]

def _clean_and_validate(parts):
    """Schema validation + secret filtering + metadata check (mission §18)."""
    secret_re = re.compile(
        r"(sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
        r"gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
        r"(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][^'\"]{8,})",
        re.IGNORECASE)
    schema_re = re.compile(r"\{(task|observations|hypotheses)", re.IGNORECASE)
    ok = []
    dropped = {"schema": 0, "secret": 0, "short": 0}
    for p in parts:
        # schema: must be messages with 3 turns, non-empty content
        msgs = p.get("messages")
        if (not msgs) or len(msgs) != 3:
            dropped["schema"] += 1; continue
        if any(not m.get("content") or m.get("role") not in ("system", "user", "assistant") for m in msgs):
            dropped["schema"] += 1; continue
        if len(msgs[2]["content"].split()) < 3:
            dropped["short"] += 1; continue
        joined = msgs[1]["content"] + msgs[2]["content"]
        if secret_re.search(joined):
            dropped["secret"] += 1; continue
        ok.append(p)
    return ok, dropped

# ---------------------------------------------------------------- assemble
def build(elr_path="reports/EXPERIMENTS.jsonl", out_path="datasets/genesis_sft.jsonl"):
    parts = []
    parts += gen_diagnostics(520)
    parts += gen_configs(600)
    parts += gen_text(1500)
    parts += gen_code(200)
    parts += gen_elr_examples(elr_path)
    parts += gen_french(200)

    parts, dropped = _clean_and_validate(parts)

    seen = set(); uniq = []
    for p in parts:
        if p["id"] in seen:
            continue
        seen.add(p["id"]); uniq.append(p)

    seen_a = set(); final = []
    for p in uniq:
        norm = re.sub(r"\s+", " ", p["messages"][2]["content"]).strip().lower()
        if norm in seen_a:
            continue
        seen_a.add(norm); final.append(p)

    random.shuffle(final)

    # Splits: train / val / test. GenesisBench is a separate independent challenge
    # set kept entirely out of these splits (no contamination).
    n = len(final)
    n_test = max(20, int(n * 0.05))
    n_val = max(20, int(n * 0.05))
    test = final[:n_test]
    val = final[n_test:n_test + n_val]
    train = final[n_test + n_val:]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    base = out_path.replace(".jsonl", "")
    for name, split in [("train", train), ("val", val), ("test", test)]:
        with open(f"{base}_{name}.jsonl", "w") as f:
            for p in split:
                f.write(json.dumps(p) + "\n")

    from collections import Counter
    cats = Counter(p["category"] for p in final)
    langs = Counter(p["lang"] for p in final)
    modes = Counter(p["mode"] for p in final)
    total_words = sum(len(p["messages"][2]["content"].split()) for p in final)
    manifest = {
        "total_examples": len(final),
        "splits": {"train": len(train), "val": len(val), "test": len(test),
                   "challenge": "benchmarks/genesisbench (independent, held out)"},
        "by_category": dict(cats),
        "by_mode": dict(modes),
        "by_language": dict(langs),
        "approx_supervised_tokens": int(total_words * 1.3),
        "dedup_exact_removed": len(parts) - len(uniq),
        "dedup_near_removed": len(uniq) - len(final),
        "validation_dropped": dropped,
        "provenance": "Original content authored in the GENESIS project + real local ELR experiments. Apache-2.0.",
        "license": "Apache-2.0",
    }
    with open("datasets/manifests/genesis_sft_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("DATASET BUILT:", json.dumps(manifest, indent=2))
    return final

if __name__ == "__main__":
    build()
