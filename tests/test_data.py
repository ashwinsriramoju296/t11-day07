import json
import os

ROOT = os.path.dirname(os.path.dirname(__file__))
PROCESSED = os.path.join(ROOT, "data", "processed")
COUNTS = os.path.join(ROOT, "data", "counts.json")


def _load(name):
    rows = []
    with open(os.path.join(PROCESSED, name), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_processed_files_exist():
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        assert os.path.exists(os.path.join(PROCESSED, name))


def test_counts_match_files():
    with open(COUNTS, encoding="utf-8") as f:
        c = json.load(f)
    tr = _load("train.jsonl")
    va = _load("val.jsonl")
    te = _load("test.jsonl")
    assert len(tr) == c["train"]
    assert len(va) == c["val"]
    assert len(te) == c["test"]
    assert len(tr) + len(va) + len(te) == c["cleaned_rows"]


def test_no_empty_fields():
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        for r in _load(name):
            assert r["input"].strip()
            assert r["target"].strip()


def test_no_duplicate_inputs():
    seen = set()
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        for r in _load(name):
            assert r["input"] not in seen
            seen.add(r["input"])


def test_input_has_prefix():
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        for r in _load(name):
            assert r["input"].startswith("summarize: ")


def test_counts_raw_at_least_cleaned():
    with open(COUNTS, encoding="utf-8") as f:
        c = json.load(f)
    assert c["raw_category_rows"] >= c["cleaned_rows"]
    assert c["cleaned_rows"] > 0
