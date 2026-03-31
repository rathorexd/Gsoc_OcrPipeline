"""
evaluation/evaluator.py
========================
WER / CER evaluation against FUNSD gold labels (or any reference TSV).

Usage
-----
python evaluation/evaluator.py \
    --predictions predictions.txt \
    --references  references.txt

TSV format (one document per line, tab-separated):
    <doc_id>\t<text>
Or plain text (one line per document, same order for predictions & references).
"""

import argparse
import json
from pathlib import Path
from jiwer import wer, cer


def load_lines(path: str) -> list[str]:
    """Load text lines, stripping BOM and trailing whitespace."""
    return Path(path).read_text(encoding="utf-8-sig").splitlines()


def parse_tsv_or_plain(lines: list[str]) -> list[str]:
    """Accept either TSV (id\\ttext) or plain one-per-line format."""
    parsed = []
    for line in lines:
        if "\t" in line:
            _, text = line.split("\t", 1)
            parsed.append(text.strip())
        else:
            parsed.append(line.strip())
    return parsed


def evaluate(predictions: list[str], references: list[str]) -> dict:
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs "
            f"{len(references)} references."
        )

    # jiwer operates on full corpora; join with newline for corpus-level metrics
    pred_corpus = "\n".join(predictions)
    ref_corpus = "\n".join(references)

    results = {
        "num_documents": len(predictions),
        "WER": round(wer(ref_corpus, pred_corpus), 4),
        "CER": round(cer(ref_corpus, pred_corpus), 4),
    }

    # Per-document scores
    per_doc = []
    for i, (p, r) in enumerate(zip(predictions, references)):
        per_doc.append({
            "doc_index": i,
            "WER": round(wer(r, p), 4),
            "CER": round(cer(r, p), 4),
        })
    results["per_document"] = per_doc

    return results


def main():
    parser = argparse.ArgumentParser(
        description="WER/CER evaluation for OCR pipeline outputs."
    )
    parser.add_argument(
        "--predictions", required=True,
        help="Path to file with OCR predictions (one per line or TSV)."
    )
    parser.add_argument(
        "--references", required=True,
        help="Path to file with gold references (same format)."
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional JSON file to write results to.",
    )
    args = parser.parse_args()

    preds = parse_tsv_or_plain(load_lines(args.predictions))
    refs = parse_tsv_or_plain(load_lines(args.references))

    results = evaluate(preds, refs)

    print(f"\n{'='*40}")
    print(f"  Evaluation Results")
    print(f"{'='*40}")
    print(f"  Documents : {results['num_documents']}")
    print(f"  WER       : {results['WER']:.4f}  ({results['WER']*100:.2f}%)")
    print(f"  CER       : {results['CER']:.4f}  ({results['CER']*100:.2f}%)")
    print(f"{'='*40}\n")

    if args.output:
        Path(args.output).write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        print(f"Results written to {args.output}")

    return results


if __name__ == "__main__":
    main()
