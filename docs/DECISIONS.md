# GENESIS — Decision Log

Independent AI Research by Twyx22. All decisions taken autonomously during the
overnight build. Timestamps in project order.

## D1 — Environment reality check (before anything else)
- Detected: Arch Linux, kernel 7.3.10-rt2 (PREEMPT_RT), AMD Ryzen 5 9600X (6C/12T),
  30 GB RAM, 333 GB free NVMe.
- GPU: **AMD Radeon RX 7900 XT, 20 GB, gfx1100** (Navi 31 / RDNA3) present and usable
  (`/dev/kfd`, `/dev/dri/renderD128`). Secondary iGPU: Radeon 610M (gfx1036) — ignored.
- ROCm userspace was NOT installed; Python was 3.14 with NO ML packages.
- **Decision:** install ROCm + PyTorch the native Arch way (`python-pytorch-opt-rocm`
  2.16.0, ROCm 10.2) which targets Python 3.14 + gfx1100. Verified a real GPU matmul.
  Isolated the Python env in `Genesis/.venv` with `--system-site-packages` so it sees
  the system ROCm torch while the HF stack stays isolated.
- Result: PyTorch 2.16.0 + HIP 7.17.0, `torch.cuda.is_available() == True`.

## D2 — Hugging Face access verified BEFORE training (mission §9)
- Authenticated identity: **Twyx-22** (Matthieu Simon) — matches the creator. Write
  token present. No organizations. (Note: GitHub user is `Twyx22`, HF user is `Twyx-22`.)
- Target repo IDs under `Twyx-22/Genesis-*` are available (no collisions).
- Other unrelated "Genesis" models exist (different owners); the `Twyx-22` namespace
  clearly distinguishes this project. Token never logged or exported.
- **Decision:** final repo naming `Twyx-22/Genesis-1.7B` (+ `-GGUF`), Apache-2.0.

## D3 — Base-model selection (mission §10)
- Searched current open models (Dec 2026). Shortlisted Apache-2.0 compact models.
- Downloaded and ran a baseline GenesisBench comparison:
  - **Qwen3-1.7B: mean 0.5791** (diagnostics 0.579, structured 0.900, coding 0.860)
  - Qwen3-0.6B: mean 0.5095
- **Decision:** base model = **Qwen3/Qwen3-1.7B**. Best measured capability, within the
  1–3 B target, Apache-2.0 (fine-tuning + redistribution OK), trains with LoRA on 20 GB.
- Weakest baseline skills to target: `missing_information` (0.233) and
  `training_design` (0.405). Training data was built to address these.

## D4 — Data provenance & ToS (mission §7, §15)
- **Decision:** training data is ORIGINAL content authored within this project plus
  REAL local ELR experiments — NOT bulk third-party model outputs.
- Rationale: could not verify third-party model ToS for using outputs as public
  training data. Priorities list ranks "Licenses and authorizations" above all, so the
  corpus is original and released Apache-2.0. This is a conservative, defensible choice.
- Real ELR data comes from an actual experiment harness (see D5).

## D5 — Experimental Learning Records (innovation, mission §5)
- Built `genesis/experiments/elr_harness.py` which runs REAL tiny-transformer
  experiments inducing genuine failure modes on this GPU and records OBSERVED metrics.
- 9 real records produced (LR-high divergence to loss 831, overfitting gap train 0.002 /
  val 8.77, real fp16 NaN/Inf vs fp32 stable, etc.). These are measured, not simulated.
- Records are converted into SFT examples that teach evidence-grounded reasoning
  (observation vs hypothesis vs measured result).

## D6 — Dataset construction (mission §15–18)
- Context-aware synthesis: assistant responses are computed from the specific scenario
  (VRAM, model size, method) with concrete values — not canned duplicates.
- Quality gate: exact dedup + near-dup dedup + schema validation + secret filtering.
  Final: **844 unique examples**, ~151k supervised tokens, balanced across categories
  (diagnostics 41%, missing_info 14%, gpu_infra 11%, evaluation, training_design,
  architecture, deployment, dataset_engineering, + real experimental, coding, French).
- Splits: train 760 / val 42 / test 42. **GenesisBench (41 items) is a separate
  independent challenge set, entirely held out of training** (no contamination).
- Language: English technical (primary) + ~10% French.

## D7 — Benchmark (mission §19)
- `GenesisBench` = 41 items across 10 categories, scored by DETERMINISTIC validators
  (JSON validity, required keys, config validity, code compiles) + critical-element
  coverage + correctness anchors. Not an external LLM judge as sole evidence.
- Baselines recorded BEFORE training (see D3). Frozen items and decoding (greedy).

## D8 — Training method (mission §20–21)
- LoRA SFT (PEFT r=32, alpha=64, target q/k/v/o/gate/up/down), bf16, gradient
  checkpointing, effective batch 16 (2 x 8), LR 1e-4 cosine + warmup, seq 1024.
- Assistant-only label masking via the tokenizer chat template (thinking disabled) so
  training matches evaluation prompt format.
- Chosen over full FT (overfits 760 examples / forgetting) and QLoRA (not needed for
  1.7B on 20 GB; bf16 LoRA is cleaner on AMD). Hardware qualification smoke-tested
  before the real run (forward/backward, LoRA 34.8M trainable = 1.99%).

## D9 — Honesty constraints (mission §1, §5, §14, §28)
- Never fabricate benchmarks, measurements, or experiments. Distinguish recommendations
  from measured results throughout the model's behavior and the documentation.
- If qualification criteria are not met, publish only as experimental/preview with
  explicit limitations, or do not publish weights (Level E).
