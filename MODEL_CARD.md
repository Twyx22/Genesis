---
language:
  - en
  - fr
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
library_name: transformers
pipeline_tag: text-generation
tags:
  - machine-learning-engineering
  - fine-tuning
  - lora
  - ml-diagnostics
  - training-config
  - qwen3
  - experimental-intelligence
  - specialized
  - research
metrics:
  - accuracy
  - custom
---

# GENESIS-1.7B

**Intelligence for building intelligence.**

GENESIS is a compact, specialized language model for **machine-learning engineering**.
It helps researchers, developers and engineers design, create, train, diagnose,
optimize, evaluate and deploy AI models through evidence-driven technical reasoning.

Its central competency is **Experimental Intelligence** — reasoning over complete,
verifiable experimental cycles and strictly distinguishing a *hypothesis*, an
*observation*, a *correlation*, a *proof*, a *decision*, and a *measured result*.
GENESIS is trained not to fabricate benchmarks, measurements or experiments.

> Independent AI Research by **Twyx22** (Matthieu Simon).

---

## Model description

- **Base model:** [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0).
- **Architecture:** decoder-only Transformer (Qwen3) with RoPE and GQA.
- **Parameters:** ~1.7 B (1,755,440,128 total; 34,865,152 LoRA-trained = 1.99%).
- **Languages:** English (technical) + French.
- **License:** Apache-2.0 (base model, training data and derived weights are
  redistribution-compatible).

## Intended use

GENESIS operates across nine modes: `DESIGN`, `DATA`, `TRAIN`, `DIAGNOSE`, `OPTIMIZE`,
`EVALUATE`, `DEPLOY`, `RESEARCH`, `REVIEW`. Typical uses:

- Diagnosing training failures (overfitting, NaN, OOM, masking/label bugs, instability).
- Generating realistic training configurations for a given hardware budget.
- Dataset design, cleaning, de-duplication and contamination control.
- Building and interpreting evaluations; distinguishing measured results from estimates.
- Deployment planning (formats, quantization, runtimes) and recognizing model limits.

**Out of scope:** high-stakes autonomous decisions, general-knowledge authority, or any
use where fabricated specifics would be harmful. Verify critical claims.

## Training procedure

- **Method:** Supervised Fine-Tuning with LoRA (PEFT), assistant-only loss masking.
- **Precision:** bfloat16; gradient checkpointing.
- **Hyperparameters:** LoRA r=32, α=64, dropout=0.05; LR 1e-4 cosine + 30 warmup;
  effective batch 16 (2 × 8 accumulation); max sequence length 1024; 2.5 epochs;
  seed 22.
- **Hardware:** AMD Radeon RX 7900 XT (20 GB, gfx1100), ROCm 10.2, PyTorch 2.16 / HIP 7.17.
- **Wall-clock training time:** ~5 minutes (120 optimizer steps).
- **Final training loss:** ~1.00; **final validation loss:** ~0.05 (on the held-out
  SFT validation split).

## Dataset

Built for this project: **844 unique examples**, ~151,000 supervised tokens, balanced
across the skill taxonomy (diagnostics, missing-information recognition, GPU infra,
evaluation, training design, deployment, architecture, dataset engineering, plus real
experimental records, code and French). Quality-gated with exact + near-duplicate
de-duplication, schema validation and secret/PII filtering.

Training data is **original authored content plus real local experiments** (a tiny-
transformer experiment harness that induces genuine failure modes and records observed
metrics). No bulk third-party model outputs were used as training data. See
[`DATASET_CARD.md`](DATASET_CARD.md).

## Evaluation

We evaluate on **GenesisBench**, a 41-item specialized benchmark (10 categories) scored
by deterministic validators (JSON validity, required keys, YAML-config validity, code
compilation) plus critical-element coverage and correctness anchors — not an external
LLM judge as sole evidence. GenesisBench is held out of training entirely (no
contamination). Decoding is greedy for reproducibility.

**Base vs fine-tuned (same 41 items, same scorer, greedy decoding):**

| Category | Base (Qwen3-1.7B) | GENESIS-1.7B | Δ |
|---|---|---|---|
| **overall mean** | **0.594** | **0.639** | **+0.046** |
| missing_information | 0.233 | 0.633 | **+0.400** |
| training_design | 0.525 | 0.654 | **+0.129** |
| deployment | 0.543 | 0.621 | +0.078 |
| diagnostics | 0.579 | 0.610 | +0.031 |
| gpu_infra | 0.550 | 0.571 | +0.021 |
| architecture | 0.536 | 0.557 | +0.021 |
| evaluation | 0.612 | 0.612 | 0.000 |
| structured_output | 0.900 | 0.900 | 0.000 |
| coding | 0.860 | 0.856 | −0.004 |
| dataset_engineering | 0.655 | 0.596 | −0.059 |

**Interpretation (honest).** The overall mean improves by **+4.6 points**. The gains
concentrate exactly where training data was aimed — recognizing **missing
information** (+40 pts) and **training-config generation** (+13 pts), the two weakest
baseline skills. General coding is preserved (−0.004, i.e. no meaningful catastrophic
forgetting). One small regression appears in `dataset_engineering` (−0.059). The
ambitious target of ≥10 points on the **overall** mean is not met (the baseline was
already strong on structured output / coding, leaving little headroom there); on the
**targeted sub-skills** the improvement exceeds 10 points. This release is therefore
positioned as **experimental / preview** with these limitations stated openly.

Sample sizes: 41 items overall; per-category 2–5 items each (see GenesisBench).
Raw per-item scores: `reports/BASELINE.json`, `reports/EVALUATION.json`.

### Methodological limitations
- 41 items is a small sample; per-category differences carry wide uncertainty.
- Scoring is heuristic (element coverage + anchors); it rewards surfacing decisive
  factors, not full correctness in every case.
- A specialized benchmark does **not** establish general superiority over other models.
- Deterministic greedy decoding removes sampling variance but not item-selection bias.

## Quantized variants

A `-GGUF` repository provides **Q4_K_M**, **Q5_K_M** and **Q8_0** builds for
llama.cpp / Ollama. Guidance: Q4_K_M is the default for local use (best size/quality),
Q5_K_M for higher fidelity, Q8_0 near-lossless but largest. Choose by your memory
budget and measure the real quality drop on your tasks.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Twyx-22/Genesis-1.7B")
model = AutoModelForCausalLM.from_pretrained("Twyx-22/Genesis-1.7B", dtype="bfloat16", device_map="auto")

messages = [
    {"role": "system", "content": "You are GENESIS, a specialized AI model for machine-learning engineering."},
    {"role": "user", "content": "My training loss decreases while validation loss increases. Diagnose and propose an experiment."},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True))
```

Recommended generation settings: `temperature=0.6`, `top_p=0.95`, `top_k=20`,
`max_new_tokens` up to 1024, `context length` 32768 (base capability).

## Limitations & risks
- **Specialized, not general:** strong in ML-engineering reasoning; weaker outside it.
- **Can hallucinate:** it may still produce fluent but wrong specifics (especially
  numbers); it is trained to flag uncertainty, not to be infallible.
- **Knowledge cutoff:** no live knowledge; may be outdated.
- **Synthetic/derived data:** some training scenarios are illustrative; real-ELR
  examples are genuinely measured but on tiny tasks and are not universal.
- **Not a substitute for expert judgment** in high-stakes settings.

## Reproducibility
Deterministic seed (22), frozen benchmark items, published training config, and an
idempotent pipeline (`run_autonomous.py`) covering data → baseline → training →
export → quantization → evaluation → (conditional) publication. See `docs/DECISIONS.md`.

## Citation
```bibtex
@software{genesis2026,
  author = {Matthieu Simon (Twyx22)},
  title  = {GENESIS: Intelligence for building intelligence},
  year   = {2026},
  url    = {https://huggingface.co/Twyx-22/Genesis-1.7B},
  license = {Apache-2.0}
}
```
