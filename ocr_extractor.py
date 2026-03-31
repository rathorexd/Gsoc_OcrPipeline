"""
ocr_extractor.py
================
TrOCR-based text extractor for full document pages.

Key design decision
-------------------
TrOCR (VisionEncoderDecoder) is a *line-level* model — feeding it a full page
produces poor results.  Instead, this module does:

  1. Horizontal-projection line segmentation  (classical CV, no layout model)
     → splits a page into individual text-line images
  2. TrOCR inference on each line
  3. Aggregation of text + mean confidence across all lines

This gives page-level OCR without bounding boxes or a second model,
and the resulting confidence can feed directly into Stage 3's α-gate.
"""

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from config import TROCR_MODEL, TROCR_MAX_TOKENS


# ─────────────────────────────────────────────────────────────────────────── #
# Line segmentation helpers                                                    #
# ─────────────────────────────────────────────────────────────────────────── #

def _binarise(image: Image.Image, threshold: int = 127) -> np.ndarray:
    """Grayscale → inverted binary array (dark ink = 1, background = 0)."""
    gray = np.array(image.convert("L"))
    return (gray < threshold).astype(np.uint8)


def _horizontal_projection(binary: np.ndarray) -> np.ndarray:
    """Sum dark-pixel counts per row → 1-D projection profile."""
    return binary.sum(axis=1)


def _find_line_intervals(
    projection: np.ndarray,
    min_gap: int = 4,
    min_height: int = 8,
) -> list[tuple[int, int]]:
    """
    Return (top, bottom) row pairs for each text-line band.

    A 'gap' is a contiguous run of rows with zero (or near-zero) ink.
    Lines thinner than `min_height` pixels are discarded.
    """
    in_line = False
    start = 0
    intervals = []

    for row, count in enumerate(projection):
        if not in_line and count > 0:
            in_line = True
            start = row
        elif in_line and count == 0:
            in_line = False
            if row - start >= min_height:
                intervals.append((start, row))

    if in_line and len(projection) - start >= min_height:
        intervals.append((start, len(projection)))

    # Merge intervals separated by a gap smaller than min_gap
    merged = []
    for interval in intervals:
        if merged and interval[0] - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], interval[1])
        else:
            merged.append(list(interval))

    return [tuple(iv) for iv in merged]


def segment_lines(
    image: Image.Image,
    padding: int = 4,
    min_gap: int = 6,
    min_height: int = 10,
) -> list[Image.Image]:
    """
    Split a document page into individual text-line PIL Images.
    Returns a list ordered top → bottom. Falls back to the full image if
    segmentation produces fewer than 2 lines (e.g. image is already a crop).
    """
    binary = _binarise(image)
    proj = _horizontal_projection(binary)
    intervals = _find_line_intervals(proj, min_gap=min_gap, min_height=min_height)

    if len(intervals) < 2:
      
        return [image]

    W = image.width
    H = image.height
    crops = []
    for top, bot in intervals:
        top_pad = max(0, top - padding)
        bot_pad = min(H, bot + padding)
        crops.append(image.crop((0, top_pad, W, bot_pad)))

    return crops




class TrOCRExtractor:
    """
    Page-level TrOCR extractor.

    Internally segments the page into text lines via horizontal projection,
    runs TrOCR on each line, and aggregates into a single result dict.

    Parameters
    ----------
    model_name : str
        HuggingFace model id.  Recommended choices:
          • microsoft/trocr-base-printed       (printed text)
          • microsoft/trocr-large-handwritten  (cursive / historical)
    device : str | None
        'cuda', 'cpu', or None (auto-detect).
    """

    def __init__(self, model_name: str = None, device: str = None):
        model_name = model_name or TROCR_MODEL

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"Loading TrOCR  model={model_name}  device={self.device}")
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(
            self.device
        )
        self.model.eval()
        print("TrOCR ready.\n")

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def extract(self, image: Image.Image) -> dict:
        """
        Run page-level OCR via line segmentation + TrOCR.

        Returns
        -------
        {
            "text":       str,   # full page transcription (newline-separated lines)
            "confidence": float  # mean confidence across all lines ∈ [0, 1]
        }
        """
        lines = segment_lines(self._to_rgb(image))
        return self._run_on_lines(lines)

    def extract_enhanced(
        self,
        image: Image.Image,
        contrast_factor: float = 1.5,
        rotation_deg: float = 0.0,
    ) -> dict:
        """
        Re-extract with optional contrast boost and rotation.
        Called by Stage 3 confidence-gate when composite score < α.
        """
        img = self._to_rgb(image.copy())
        if rotation_deg != 0.0:
            img = img.rotate(rotation_deg, expand=True, fillcolor=(255, 255, 255))
        img = ImageEnhance.Contrast(img).enhance(contrast_factor)
        # Also apply a mild sharpening pass to help on blurry scans
        img = img.filter(ImageFilter.SHARPEN)
        return self.extract(img)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _run_on_lines(self, lines: list[Image.Image]) -> dict:
        """Batch-infer TrOCR on a list of line images; aggregate results."""
        texts = []
        confidences = []

        for line_img in lines:
            text, conf = self._infer_single(line_img)
            if text.strip():          # skip blank lines
                texts.append(text.strip())
                confidences.append(conf)

        full_text = "\n".join(texts)
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return {"text": full_text, "confidence": mean_conf}

    def _infer_single(self, line_img: Image.Image) -> tuple[str, float]:
        """Run TrOCR on one line image. Returns (text, confidence)."""
        pixel_values = self.processor(
            images=line_img.convert("RGB"), return_tensors="pt"
        ).pixel_values.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                output_scores=True,
                return_dict_in_generate=True,
                max_new_tokens=TROCR_MAX_TOKENS,
            )

        text = self.processor.batch_decode(
            outputs.sequences, skip_special_tokens=True
        )[0]

        confidence = self._mean_confidence(outputs.scores)
        return text, confidence

    

    @staticmethod
    def _to_rgb(image: Image.Image) -> Image.Image:
        return image.convert("RGB") if image.mode != "RGB" else image

    @staticmethod
    def _mean_confidence(scores) -> float:
        """
        Mean of per-step argmax softmax probabilities.
        Standard confidence proxy for autoregressive generation.
        """
        if not scores:
            return 0.0
        probs = [
            torch.softmax(step, dim=-1).max(dim=-1).values.item()
            for step in scores
        ]
        return float(np.mean(probs))
