"""Scoring helpers for the summarization task.

Metric (one line): ROUGE-L F1 between predicted and reference summary
(token level, computed with rouge_score).
"""
from rouge_score import rouge_scorer

_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def score_one(pred: str, ref: str) -> float:
    pred = (pred or "").strip()
    ref = (ref or "").strip()
    if not ref:
        return 0.0
    if not pred:
        return 0.0
    return float(_SCORER.score(ref, pred)["rougeL"].fmeasure)


def score_batch(preds, refs):
    if len(preds) != len(refs):
        raise ValueError("preds and refs must have same length")
    if not preds:
        return 0.0
    return sum(score_one(p, r) for p, r in zip(preds, refs)) / len(preds)
