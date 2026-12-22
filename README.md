# GENESIS

**Intelligence for building intelligence.**

GENESIS is a compact, specialized language model for **machine-learning engineering**.
It assists researchers, developers and engineers in the design, creation, training,
diagnosis, optimization, evaluation and deployment of AI models through evidence-driven
technical reasoning.

Independent AI Research by **Twyx22** (Matthieu Simon).

---

## Why GENESIS

Most assistants know the PyTorch docs. GENESIS is built to reason about **ML
experiments**: to turn an objective, a hardware budget, a dataset, a training config,
metrics and errors into concrete, verifiable technical decisions — and to know what
experiment to run next.

Its core competency is **Experimental Intelligence**: learning from complete,
verifiable experimental cycles and strictly distinguishing a *hypothesis*, an
*observation*, a *correlation*, a *proof*, a *decision*, and a *measured result*.
It is trained not to fabricate benchmarks or experiments.

> GENESIS is a specialized model, not a general intelligence and not a self-improving
> system. See **Limitations**.

## Operating modes

`DESIGN` · `DATA` · `TRAIN` · `DIAGNOSE` · `OPTIMIZE` · `EVALUATE` · `DEPLOY` ·
`RESEARCH` · `REVIEW`

## Model

| | |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` (selected by measured GenesisBench comparison) |
| Architecture | decoder-only Transformer (Qwen3), RoPE, GQA |
| Parameters | ~1.7 B (1,755,440,128) |
| Training method | LoRA SFT (PEFT, r=32, α=64), bf16, assistant-only loss |
| Trained on | RX 7900 XT (20 GB, gfx1100), ROCm |
| License | Apache-2.0 (base + data + derived weights) |

Full details in [`MODEL_CARD.md`](MODEL_CARD.md). Dataset details in
[`DATASET_CARD.md`](DATASET_CARD.md).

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
out = model.generate(**tok(text, return_tensors="pt").to(model.device), max_new_tokens=512, do_sample=False)
print(tok.decode(out[0][tok(text, return_tensors="pt").input_ids.shape[1]:], skip_special_tokens=True))
```

Quantized GGUF builds (for llama.cpp / Ollama) are published in the `-GGUF` repository.

## Repository layout

```
configs/          training / evaluation / inference configs
genesis/          data, experiments, training, evaluation, export, release
datasets/         SFT dataset + manifests + schemas
benchmarks/       GenesisBench (independent held-out challenge set)
scripts/          runnable pipeline scripts
tests/            unit + integration tests
reports/          PROJECT_STATE, EXPERIMENTS, BASELINE, EVALUATION, metrics
assets/brand/     logo, mark, banner
docs/             DECISIONS.md and notes
```

## Reproducing

See `run_autonomous.py` and `scripts/`. The pipeline is idempotent: dataset build,
baseline, training, export, quantization and (conditional) publication are separate
stages that can be re-run or resumed.

## License

Apache-2.0. This project is independent and has **no mandatory dependency** on any
orchestration framework; it runs in standard ML ecosystems.
