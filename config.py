"""
config.py — Central configuration for the OCR pipeline.

Edit this file to change model endpoints, thresholds, etc.
All pipeline modules import from here so there is a single source of truth.
"""

import os

# ── vLLM server ──────────────────────────────────────────────────────────── #

# Override with env var: VLLM_BASE_URL=http://my-server:8000/v1
VLLM_BASE_URL: str = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")

# The model name as registered in vLLM (--served-model-name or default HF id)
VLLM_MODEL_NAME: str = os.getenv("VLLM_MODEL_NAME", "Qwen/Qwen2-VL-2B-Instruct")

# ── TrOCR ────────────────────────────────────────────────────────────────── #

# Options:
#   microsoft/trocr-base-printed      — printed text, lighter
#   microsoft/trocr-large-handwritten — handwritten / cursive, recommended
#                                       for historical Spanish documents
TROCR_MODEL: str = os.getenv("TROCR_MODEL", "microsoft/trocr-base-printed")

# ── Confidence gate ───────────────────────────────────────────────────────── #

# Composite confidence threshold α.
# (TrOCR_score + VLM_score) / 2 < CONFIDENCE_THRESHOLD → re-extract
CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.75"))

# ── Generation limits ─────────────────────────────────────────────────────── #

# Max new tokens per VLM call (per stage)
STAGE1_MAX_TOKENS: int = 400
STAGE2_MAX_TOKENS: int = 700
STAGE3_MAX_TOKENS: int = 256
STAGE4_MAX_TOKENS: int = 2048

# TrOCR max generation tokens
TROCR_MAX_TOKENS: int = 512

# ── Image enhancement (Stage 3 retry) ────────────────────────────────────── #

ENHANCE_CONTRAST_FACTOR: float = 1.5   # applied when composite score < α
ENHANCE_ROTATION_DEG: float = 0.0      # set non-zero if deskew is needed
