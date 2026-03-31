"""
smoke_test.py — Quick import + instantiation check (no GPU required).

Run before launching the full pipeline to catch dependency issues early:
    python smoke_test.py

Checks:
  1. All project modules import without errors.
  2. config.py exposes the expected constants.
  3. TrOCRExtractor loads on CPU with a synthetic white image.
  4. VLLMClient can be instantiated (does NOT make a network call).
  5. AgenticOCRPipeline constructor accepts keyword arguments.
"""

import sys
import traceback
import argparse

parser = argparse.ArgumentParser(description="OCR Pipeline Smoke Test")
parser.add_argument(
    "--quick",
    action="store_true",
    help="Skip TrOCR model download (import-only checks)",
)
args = parser.parse_args()

PASS = "✓"
FAIL = "✗"
results = []


def check(label: str, fn):
    try:
        fn()
        print(f"  {PASS}  {label}")
        results.append((label, True))
    except Exception as exc:
        print(f"  {FAIL}  {label}")
        print(f"       {type(exc).__name__}: {exc}")
        results.append((label, False))


print("\n══════════════════════════════════════════")
print("  OCR Pipeline  —  Smoke Test")
print("══════════════════════════════════════════\n")

# ── 1. Config ────────────────────────────────────────────────────────────── #
def _check_config():
    import config
    required = [
        "VLLM_BASE_URL", "VLLM_MODEL_NAME", "TROCR_MODEL",
        "CONFIDENCE_THRESHOLD",
        "STAGE1_MAX_TOKENS", "STAGE2_MAX_TOKENS",
        "STAGE3_MAX_TOKENS", "STAGE4_MAX_TOKENS",
        "TROCR_MAX_TOKENS",
        "ENHANCE_CONTRAST_FACTOR", "ENHANCE_ROTATION_DEG",
    ]
    missing = [k for k in required if not hasattr(config, k)]
    if missing:
        raise AttributeError(f"Missing keys in config.py: {missing}")

check("config.py — all constants present", _check_config)

# ── 2. Module imports ─────────────────────────────────────────────────────── #
check("vllm_client.py   imports OK", lambda: __import__("vllm_client"))
check("ocr_extractor.py imports OK", lambda: __import__("ocr_extractor"))
check("pipeline.py      imports OK", lambda: __import__("pipeline"))
check("evaluation pkg   imports OK", lambda: __import__("evaluation"))

# ── 3. TrOCR on CPU with a synthetic image ───────────────────────────────── #
def _check_trocr():
    from PIL import Image as PILImage
    from ocr_extractor import TrOCRExtractor, segment_lines
    import config
    # Force CPU so smoke test works without GPU
    extractor = TrOCRExtractor(model_name=config.TROCR_MODEL, device="cpu")
    # 200×60 synthetic white page — triggers line segmentation code path
    img = PILImage.new("RGB", (200, 60), color=(255, 255, 255))
    lines = segment_lines(img)
    assert isinstance(lines, list) and len(lines) >= 1
    result = extractor.extract(img)
    assert "text" in result and "confidence" in result, "Missing keys in extract() output"
    assert 0.0 <= result["confidence"] <= 1.0, "Confidence out of [0,1] range"

if args.quick:
    print("  ⚡ --quick: skipping TrOCR model download")
else:
    check("TrOCRExtractor   — instantiate + extract (CPU)", _check_trocr)

# ── 4. VLLMClient instantiation (no network call) ────────────────────────── #
def _check_vllm_client():
    from vllm_client import VLLMClient
    client = VLLMClient()           # just checks __init__, no HTTP request
    assert hasattr(client, "analyze_layout")
    assert hasattr(client, "extract_visual_content")
    assert hasattr(client, "verify_ocr")
    assert hasattr(client, "correct_and_assemble")

check("VLLMClient       — all 4 role methods present", _check_vllm_client)

# ── 5. Pipeline constructor ───────────────────────────────────────────────── #
def _check_pipeline_init():
    # We only test __init__ signature; TrOCR would load so we mock it
    import unittest.mock as mock
    with mock.patch("ocr_extractor.TrOCRExtractor.__init__", return_value=None):
        from pipeline import AgenticOCRPipeline
        p = AgenticOCRPipeline.__new__(AgenticOCRPipeline)
        # Just verify constructor parameters exist
        import inspect
        sig = inspect.signature(AgenticOCRPipeline.__init__)
        params = list(sig.parameters.keys())
        for expected in ["vllm_base_url", "vllm_model_name", "trocr_model", "confidence_threshold"]:
            assert expected in params, f"Missing param: {expected}"

check("AgenticOCRPipeline — constructor signature", _check_pipeline_init)

# ── 6. Evaluator ─────────────────────────────────────────────────────────── #
def _check_evaluator():
    from evaluation.evaluator import evaluate
    r = evaluate(["hello world"], ["hello world"])
    assert r["WER"] == 0.0 and r["CER"] == 0.0, "Perfect match should give 0 WER/CER"
    r2 = evaluate(["helo wrold"], ["hello world"])
    assert r2["WER"] > 0.0

check("evaluator.py     — WER/CER sanity check", _check_evaluator)

# ── Summary ───────────────────────────────────────────────────────────────── #
print()
passed = sum(1 for _, ok in results if ok)
total  = len(results)
print(f"══════════════════════════════════════════")
print(f"  {passed}/{total} checks passed")
print(f"══════════════════════════════════════════\n")

if passed < total:
    sys.exit(1)
