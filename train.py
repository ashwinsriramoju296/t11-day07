"""Fine-tune T5-small with LoRA on the cleaned summarization data.

Reads data/processed/train.jsonl and val.jsonl.
Writes tuned model to models/tuned and training log to logs/training_log.json.
"""
import json
import os
import time

import torch
from peft import LoraConfig, get_peft_model, TaskType
from transformers import T5ForConditionalGeneration, T5Tokenizer

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "tuned")
LOG_PATH = os.path.join(os.path.dirname(__file__), "logs", "training_log.json")

BASE_MODEL = "t5-small"
EPOCHS = 2
BATCH_SIZE = 4
LR = 3e-4
MAX_INPUT = 256
MAX_OUTPUT = 64
SEED = 42


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main():
    torch.manual_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    train = load_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
    print("train rows:", len(train))

    tok = T5Tokenizer.from_pretrained(BASE_MODEL)
    base = T5ForConditionalGeneration.from_pretrained(BASE_MODEL)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q", "v"],
    )
    model = get_peft_model(base, lora_cfg)
    model.train()
    model.print_trainable_parameters()

    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    log = []
    step = 0
    t0 = time.time()
    for epoch in range(EPOCHS):
        import random
        random.seed(SEED + epoch)
        order = list(range(len(train)))
        random.shuffle(order)
        for i in range(0, len(order), BATCH_SIZE):
            batch_idx = order[i:i + BATCH_SIZE]
            batch = [train[j] for j in batch_idx]
            inputs = tok(
                [b["input"] for b in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT,
            )
            labels = tok(
                [b["target"] for b in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_OUTPUT,
            ).input_ids
            labels[labels == tok.pad_token_id] = -100

            out = model(**inputs, labels=labels)
            loss = out.loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            entry = {
                "step": step,
                "epoch": epoch + 1,
                "loss": round(float(loss.item()), 6),
                "elapsed_sec": round(time.time() - t0, 2),
            }
            log.append(entry)
            if step % 10 == 0 or step == 1:
                print(f"step {step} epoch {epoch+1} loss {loss.item():.4f} elapsed {time.time()-t0:.1f}s", flush=True)

    total_time = time.time() - t0
    print("training done, steps:", step, "time:", round(total_time, 1))

    model.save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)

    summary = {
        "base_model": BASE_MODEL,
        "method": "LoRA (peft) r=8 alpha=16 dropout=0.05 targets q,v",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "max_input_tokens": MAX_INPUT,
        "max_output_tokens": MAX_OUTPUT,
        "train_rows": len(train),
        "steps": step,
        "total_time_sec": round(total_time, 1),
        "final_loss": log[-1]["loss"] if log else None,
        "log": log,
    }
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved log to", LOG_PATH)


if __name__ == "__main__":
    main()
