#!/usr/bin/env bash
# GENESIS persistent training launcher (detached, survives session).
set -u
cd /home/matthieu/Genesis
source .venv/bin/activate
export HIP_VISIBLE_DEVICES=0
export HF_HOME=/home/matthieu/.cache/huggingface
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=logs/train_${STAMP}.log
echo "START $(date) -> $LOG" >> logs/launcher.log
python genesis/training/train.py \
  --model Qwen/Qwen3-1.7B \
  --out runs/genesis-lora \
  --epochs 2.5 --max_len 1024 --lr 1e-4 \
  --batch 2 --accum 8 --lora_r 32 --lora_alpha 64 --seed 22 \
  > "$LOG" 2>&1
echo "EXIT $? $(date) -> $LOG" >> logs/launcher.log
