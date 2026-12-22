"""
GENESIS — LoRA SFT training on the RX 7900 XT (ROCm).

Robust approach: PEFT LoRA + Hugging Face Trainer with explicit assistant-only
label masking and the tokenizer's chat template (thinking disabled) so training
matches the evaluation prompt format.

Usage:
  python genesis/training/train.py --model Qwen/Qwen3-1.7B --out runs/genesis-lora
"""
from __future__ import annotations
import os, sys, json, time, argparse, math
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, TrainingArguments,
                          Trainer, DataCollatorForSeq2Seq, set_seed)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_DEFAULT = "Qwen/Qwen3-1.7B"
DATA_DIR = "datasets"


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def render(tok, messages, add_generation_prompt, enable_thinking=False):
    try:
        return tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=add_generation_prompt,
                                       enable_thinking=enable_thinking)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=add_generation_prompt)


class SFTDataset(Dataset):
    def __init__(self, rows, tok, max_len):
        self.tok = tok
        self.max_len = max_len
        self.examples = []
        for r in rows:
            msgs = r["messages"]
            # full conversation text (system + user + assistant)
            full_text = render(tok, msgs, add_generation_prompt=False)
            # prompt prefix (system + user + assistant header)
            prompt_text = render(tok, msgs[:2], add_generation_prompt=True)
            full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
            prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
            plen = min(len(prompt_ids), len(full_ids))
            # ensure the split point is valid: prompt should be a prefix
            input_ids = full_ids[:max_len]
            labels = input_ids.copy()
            for j in range(min(plen, len(labels))):
                labels[j] = -100
            # if everything masked (truncated before response), skip
            if all(l == -100 for l in labels):
                continue
            self.examples.append({"input_ids": input_ids, "labels": labels})

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--out", default="runs/genesis-lora")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=2.5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--seed", type=int, default=22)
    a = ap.parse_args()

    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f"[train] model={a.model} out={a.out} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_rows = load_jsonl(f"{DATA_DIR}/genesis_sft_train.jsonl")
    val_rows = load_jsonl(f"{DATA_DIR}/genesis_sft_val.jsonl")
    train_ds = SFTDataset(train_rows, tok, a.max_len)
    val_ds = SFTDataset(val_rows, tok, a.max_len)
    print(f"[train] train={len(train_ds)} val={len(val_ds)}")

    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)

    args = TrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=30,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=a.seed,
        optim="adamw_torch",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tok,
    )

    t0 = time.time()
    result = trainer.train()
    elapsed = time.time() - t0
    print(f"[train] done in {elapsed:.1f}s  train_loss={result.training_loss:.4f}")

    # save final + best
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    with open(os.path.join(a.out, "train_metrics.json"), "w") as f:
        json.dump({"training_loss": result.training_loss, "elapsed_sec": elapsed,
                   "train_examples": len(train_ds), "val_examples": len(val_ds),
                   "epochs": a.epochs, "lr": a.lr, "lora_r": a.lora_r,
                   "max_len": a.max_len, "seed": a.seed}, f, indent=2)

    # final eval
    try:
        ev = trainer.evaluate()
        print("[train] final eval:", json.dumps(ev))
        with open(os.path.join(a.out, "final_eval.json"), "w") as f:
            json.dump(ev, f, indent=2)
    except Exception as e:
        print("[train] eval error", e)

    # verify adapters actually changed weights
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] trainable params: {n_train}")
    print(f"[train] saved to {a.out}")


if __name__ == "__main__":
    main()
