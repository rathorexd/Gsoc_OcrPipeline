# Evaluation Results

Evaluation of OCR pipeline on FUNSD subset (or custom dataset).

## Metrics

| Model / Config | WER ↓ | CER ↓ | Notes |
|---|---|---|---|
| _pending_ | — | — | Baseline — run `evaluator.py` to populate |

## How to Run

```bash
# 1. Generate predictions for your test set
python pipeline.py image1.jpg > predictions/doc1.txt
# ... repeat for all test images ...

# 2. Evaluate against gold references
python evaluation/evaluator.py \
    --predictions evaluation/predictions.txt \
    --references  evaluation/references.txt \
    --output      evaluation/results.json
```

## Notes

- WER (Word Error Rate) and CER (Character Error Rate) are the primary metrics.
- Lower is better. Typical HTR baselines on historical Spanish: WER ~30–50%.
- Reference files should contain one document per line (plain text or `id\ttext` TSV).
