"""Download, clean and split the dolly-15k summarization subset.

Dataset: databricks/databricks-dolly-15k
License: CC BY-SA 3.0
URL: https://huggingface.co/datasets/databricks/databricks-dolly-15k

Task: given a short text (context), produce a one-line summary (response).
We keep only rows whose category is 'summarization', then clean and split.
"""
import json
import os
import random
from collections import Counter

from datasets import load_dataset

SEED = 42
OUT_DIR = os.path.join(os.path.dirname(__file__), "processed")
COUNTS_PATH = os.path.join(os.path.dirname(__file__), "counts.json")

RAW_ROWS = 0
CLEANED = 0


def clean_row(r):
    ctx = (r.get("context") or "").strip()
    resp = (r.get("response") or "").strip()
    instr = (r.get("instruction") or "").strip()
    if not ctx or not resp:
        return None
    cw = len(ctx.split())
    rw = len(resp.split())
    if cw < 10 or cw > 600:
        return None
    if rw < 3 or rw > 120:
        return None
    return {
        "instruction": instr,
        "input": "summarize: " + ctx,
        "target": resp,
        "context_words": cw,
        "target_words": rw,
    }


def main():
    global RAW_ROWS, CLEANED
    os.makedirs(OUT_DIR, exist_ok=True)
    ds = load_dataset("databricks/databricks-dolly-15k")
    rows = [r for r in ds["train"] if r.get("category") == "summarization"]
    RAW_ROWS = len(rows)

    seen = set()
    cleaned = []
    for r in rows:
        c = clean_row(r)
        if c is None:
            continue
        key = c["input"]
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(c)
    CLEANED = len(cleaned)

    random.seed(SEED)
    random.shuffle(cleaned)
    n = len(cleaned)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train = cleaned[:n_train]
    val = cleaned[n_train:n_train + n_val]
    test = cleaned[n_train + n_val:]

    for name, part in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(OUT_DIR, name + ".jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = {
        "dataset": "databricks/databricks-dolly-15k",
        "license": "CC BY-SA 3.0",
        "url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        "category_filter": "summarization",
        "raw_category_rows": RAW_ROWS,
        "cleaned_rows": CLEANED,
        "deduped": True,
        "split_seed": SEED,
        "split_ratios": "0.8/0.1/0.1",
        "train": len(train),
        "val": len(val),
        "test": len(test),
    }
    with open(COUNTS_PATH, "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=2)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
