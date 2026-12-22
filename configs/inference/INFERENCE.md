# GENESIS — inference configuration (recommended)

These are starting points determined from the base model's intended use; tune to your
task and measure. GENESIS is served through standard runtimes (HF Transformers,
llama.cpp, Ollama). No proprietary runtime required.

## Recommended generation parameters

| Parameter | Value | Notes |
|---|---|---|
| temperature | 0.6 | balanced technical fluency |
| top_p | 0.95 | nucleus sampling |
| top_k | 20 | limits tail |
| max_new_tokens | 1024 | raise for long configs/code |
| repetition_penalty | 1.0 | default |
| context length | 32768 | base-model capability; keep inputs within it |
| do_sample | false | for reproducible evaluation |

For strictly deterministic/structured outputs (JSON, YAML), use `do_sample=false`
(temperature ignored) and prompt for the exact format.

## HF Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

tok = AutoTokenizer.from_pretrained("Twyx-22/Genesis-1.7B")
model = AutoModelForCausalLM.from_pretrained("Twyx-22/Genesis-1.7B", dtype=torch.bfloat16, device_map="auto")

messages = [
    {"role": "system", "content": "You are GENESIS, a specialized AI model for machine-learning engineering."},
    {"role": "user", "content": "Design a LoRA config for a 1.5B model on a 20 GB GPU."},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=1024, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
print(tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True))
```

## llama.cpp (GGUF)

```bash
llama-cli -m release/Genesis-1.7B-GGUF/Genesis-1.7B-Q4_K_M.gguf \
  -p "<|im_start|>system\nYou are GENESIS...<|im_end|>\n<|im_start|>user\nYour question<|im_end|>\n<|im_start|>assistant\n" \
  -n 1024 --temp 0.6 --top-p 0.95 --top-k 20 -c 8192
```
(Use the exact chat template shipped in the model's `tokenizer_config.json` /
`chat_template.jinja`.)

## Ollama

`Modelfile`:
```
FROM ./release/Genesis-1.7B-GGUF/Genesis-1.7B-Q4_K_M.gguf
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
"""
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER num_ctx 8192
PARAMETER stop "<|im_end|>"
```
```bash
ollama create genesis-1.7b -f Modelfile
ollama run genesis-1.7b
```

## Quantization guidance
- **Q4_K_M** — default for local/edge; best size/quality.
- **Q5_K_M** — higher fidelity, larger.
- **Q8_0** — near-lossless vs fp16, largest.
Pick the highest that fits your memory/latency budget, then measure the quality drop on
your own tasks rather than assuming.
