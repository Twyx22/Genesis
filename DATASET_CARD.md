# Dataset Card — GENESIS SFT

Specialized instruction data for machine-learning engineering, built for the GENESIS
project. Original content authored within this project plus real local experimental
records. Apache-2.0.

## Summary

| | |
|---|---|
| Total examples | 844 (unique, post-dedup) |
| Approx. supervised tokens | ~151,000 |
| Splits | train 760 / val 42 / test 42 |
| Independent challenge set | `benchmarks/genesisbench` (41 items, held out — no contamination) |
| Languages | English (technical) + ~10% French |
| License | Apache-2.0 |
| Provenance | Original authored content + real local experiments (see below) |

## Composition

| Category | Examples | Share |
|---|---:|---:|
| diagnostics | 347 | 41% |
| missing_information | 120 | 14% |
| gpu_infra | 91 | 11% |
| evaluation | 56 | 6.6% |
| training_design | 55 | 6.5% |
| deployment | 52 | 6.2% |
| architecture | 44 | 5.2% |
| dataset_engineering | 42 | 5.0% |
| experimental (real ELR) | 18 | 2.1% |
| coding | 7 | 0.8% |
| french | 12 | 1.4% |

Coverage by operating mode: DIAGNOSE 525, OPTIMIZE 63, EVALUATE 56, TRAIN 43, DATA 49,
DESIGN 40, REVIEW 36, DEPLOY 28, RESEARCH 4.

## Data sources & provenance

1. **Original authored content (dominant).** Technical scenarios, diagnostics,
   training-config generation, dataset-engineering, evaluation, architecture and
   deployment material were authored within this project. Assistant responses are
   *synthesized from the specific scenario context* (hardware VRAM, model size, method)
   with concrete, correct values — not duplicated canned answers.
2. **Real experimental records (ELR).** `genesis/experiments/elr_harness.py` runs
   genuine tiny-transformer experiments on the target GPU that induce real failure
   modes (learning-rate divergence, overfitting, label noise, incorrect masking,
   gradient clipping, fp16 numerical instability) and records **observed** metrics.
   These measured records are converted into evidence-grounded training examples.

No bulk third-party model outputs were used as training data; this avoids unverified
third-party terms-of-service issues for public release.

## Quality control

- Schema validation (3-turn messages, non-empty content) — 0 dropped.
- Secret/PII filtering (API keys, tokens, private-key blocks) — 0 dropped.
- Exact de-duplication — 2,015 removed.
- Near-duplicate de-duplication (normalized assistant text) — 179 removed.
- Metadata checks on category/mode/language.

## Formatting

Chat format (`messages`: system / user / assistant) with assistant-only label masking
at training time. The tokenizer chat template is applied with thinking disabled so
training matches inference.

## Intended use & limitations

- Intended for ML-engineering assistance: diagnosis, config generation, dataset design,
  evaluation, deployment guidance, and calibrated technical reasoning.
- **Synthetic/derived portions** mean some scenarios are illustrative; real-ELR examples
  are explicitly measured but on tiny tasks and are not universal.
- Not for high-stakes autonomous decisions; verify critical claims.
- Benchmark-beware: strong specialized scores do not imply general superiority.

## Contamination statement

`GenesisBench` (41 items) is held entirely out of the training/val/test splits and was
never used for training or hyperparameter selection. Train/eval near-duplicates were
filtered.
