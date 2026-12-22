# Changelog

All notable changes to the GENESIS project. Dates in project order (Dec 2026).

## [0.1.0] — 2026-12-22 — Initial experimental release

### Added
- Environment qualification: ROCm 10.2 + PyTorch 2.16 (HIP 7.17) on RX 7900 XT
  (gfx1100), verified with real GPU compute.
- Hugging Face access verified (account `Twyx-22`, write access, no name collisions).
- Base-model selection by measured GenesisBench comparison → **Qwen3-1.7B**.
- **GenesisBench**: 41-item specialized benchmark, 10 categories, deterministic
  scoring (validators + element coverage + anchors), held out of training.
- **ELR harness**: real tiny-transformer experiments producing 9 measured
  Experimental Learning Records (LR divergence, overfitting, label noise, masking
  errors, gradient clipping, fp16 instability, gradient accumulation).
- **SFT dataset**: 844 unique examples (~151k supervised tokens), balanced across the
  skill taxonomy, with train/val/test splits and secret/PII filtering.
- **LoRA SFT training**: Qwen3-1.7B + LoRA (r=32, α=64), bf16, assistant-only loss,
  on RX 7900 XT. Trained 2.5 epochs in ~5 min.
- **Export**: merged standalone model (safetensors) + GGUF quantization
  (Q4_K_M / Q5_K_M / Q8_0) via llama.cpp.
- **Evaluation**: base vs trained comparison on GenesisBench.
- **Publication**: automated Hugging Face upload with remote verification (runs only
  if the qualification gate passes).
- Brand identity (logo, mark, banner), model card, dataset card, README, tests.

### Fixed
- Benchmark scorer: fenced ```yaml/```json code extraction (config items were
  mis-parsed and under-scored). Baselines re-measured with the fixed scorer for a
  fair before/after comparison.

### Notes
- Training data is original authored content + real local experiments (no bulk
  third-party model outputs), Apache-2.0.
- GENESIS is a specialized model, not a general or self-improving intelligence.
