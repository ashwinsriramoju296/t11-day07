"""Evaluate baseline (pretrained T5-small) vs tuned (LoRA) on held-out test split.

Metric: ROUGE-L F1 between predicted and reference summary (token level).
Writes results/eval.json.
"""
import json
import os
import time

import torch
from peft import PeftModel
from transformers import T5ForConditionalGeneration, T5Tokenizer

from scorer import score_batch

ROOT = os.path.dirname(__file__)
DATA = os.path.join(ROOT, "data", "processed", "test.jsonl")
OUT = os.path.join(ROOT, "results", "eval.json")
BASE = "t5-small"
TUNED_DIR = os.path.join(ROOT, "models", "tuned")
MAX_INPUT = 256
MAX_OUTPUT = 64


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def generate(model, tok, texts, device):
    preds = []
    model.eval()
    with torch.no_grad():
        for t in texts:
            inp = tok(t, return_tensors="pt", truncation=True, max_length=MAX_INPUT).to(device)
            out = model.generate(**inp, max_new_tokens=MAX_OUTPUT, num_beams=2)
            preds.append(tok.decode(out[0], skip_special_tokens=True).strip())
    return preds


def main():
    device = "cpu"
    rows = load_jsonl(DATA)
    inputs = [r["input"] for r in rows]
    refs = [r["target"] for r in rows]

    tok = T5Tokenizer.from_pretrained(BASE)

    t0 = time.time()
    base_model = T5ForConditionalGeneration.from_pretrained(BASE).to(device)
    base_preds = generate(base_model, tok, inputs, device)
    base_time = time.time() - t0
    base_score = score_batch(base_preds, refs)

    t0 = time.time()
    tuned_base = T5ForConditionalGeneration.from_pretrained(BASE).to(device)
    tuned_model = PeftModel.from_pretrained(tuned_base, TUNED_DIR).to(device)
    tuned_model.eval()
    tuned_preds = generate(tuned_model, tok, inputs, device)
    tuned_time = time.time() - t0
    tuned_score = score_batch(tuned_preds, refs)

    result = {
        "dataset": "databricks/databricks-dolly-15k (summarization subset)",
        "split": "test",
        "n": len(rows),
        "metric": "ROUGE-L F1 between predicted and reference summary (token level)",
        "baseline": {
            "model": "t5-small (pretrained, zero-shot)",
            "rougeL_f1": round(float(base_score), 6),
            "wall_time_sec": round(base_time, 2),
        },
        "tuned": {
            "model": "t5-small + LoRA (this run)",
            "rougeL_f1": round(float(tuned_score), 6),
            "wall_time_sec": round(tuned_time, 2),
        },
        "delta": round(float(tuned_score - base_score), 6),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    samples = []
    for i in range(min(5, len(rows))):
        samples.append({
            "input": inputs[i][:300],
            "reference": refs[i],
            "baseline_pred": base_preds[i],
            "tuned_pred": tuned_preds[i],
        })
    with open(os.path.join(ROOT, "results", "samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
