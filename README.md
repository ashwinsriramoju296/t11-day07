# t11-day07: small-model training run

Track 11 (small models), day 7. One small-model training run with real numbers.

## Dataset

- Name: databricks/databricks-dolly-15k (summarization category only)
- Licence: CC BY-SA 3.0
- URL: https://huggingface.co/datasets/databricks/databricks-dolly-15k

Task: turn a short text into a one-line summary.
Rows: 1188 raw summarization rows, 955 after cleaning and dedup.
Split (seed 42, 80/10/10): train 764, val 95, test 96.

## Model and training

Method: LoRA (peft, r=8, alpha=16, dropout 0.05, targets q and v)
on T5-small (60M params). Trained on CPU, 2 epochs, batch size 4,
learning rate 3e-4. Trainable params: 294,912 (0.49%).
Steps: 382. Total time: 983.0 s.
Training log with loss per step: logs/training_log.json.

The tuned adapter is saved in models/tuned/.

## Eval

Metric (one line): ROUGE-L F1 between predicted and reference summary (token level).

Held-out test split, 96 rows, baseline vs tuned:

- Baseline (T5-small pretrained, zero-shot): ROUGE-L F1 = 0.342284
- Tuned (T5-small + LoRA): ROUGE-L F1 = 0.363690
- Delta: +0.021406

Numbers are in results/eval.json. The tuned model is better than the baseline.

## Serve

See docs/serving.md. Covers Magnitude and Sastra call shape, 30 s timeout, and fallback.

## Tests

```
pytest
```

12 tests pass (data pipeline and scorer).

## What I need from him

- Confirm the Dolly CC BY-SA 3.0 licence is acceptable for this track's use.
- Confirm 30 s timeout and the fallback choice in docs/serving.md match the
  agent runtime limits.
- If a GPU is available later, the same script can run more epochs; numbers
  here are CPU-only.
