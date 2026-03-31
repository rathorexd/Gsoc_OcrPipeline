"""
Hierarchical Multi-Role OCR Pipeline  —  v2
============================================

Stage 1  VLM layout analyst    Qwen2-VL describes document structure
Stage 2  TrOCR + VLM           TrOCR for text; VLM for tables/figures
Stage 3  VLM confidence gate   Verifies TrOCR output, flags bad spans
Stage 4  VLM corrector         Semantic correction + Markdown assembly

All VLM roles share a single Qwen2-VL-2B-Instruct endpoint on vLLM.
No bounding boxes required — routing is based on layout description keywords.
"""

import os
from pathlib import Path
from PIL import Image

from vllm_client import VLLMClient
from ocr_extractor import TrOCRExtractor
from document_loader import load_document
from config import (
    VLLM_BASE_URL,
    VLLM_MODEL_NAME,
    TROCR_MODEL,
    CONFIDENCE_THRESHOLD as DEFAULT_CONFIDENCE_THRESHOLD,
    ENHANCE_CONTRAST_FACTOR,
    ENHANCE_ROTATION_DEG,
)

# Keywords in Stage 1 output that activate the visual-content branch
VISUAL_KEYWORDS = ("table", "figure", "chart", "diagram", "seal", "stamp", "graph")


class AgenticOCRPipeline:
    """
    Orchestrates all four pipeline stages end-to-end.

    Single image
    ------------
    pipeline = AgenticOCRPipeline()
    md = pipeline.process_document("page.jpg")

    PDF or batch (images / directory)
    ----------------------------------
    results = pipeline.process_batch(
        "document.pdf",          # or a directory path
        output_dir="transcriptions/",
    )
    # results is a list of {page_num, source, markdown, output_file}
    """

    def __init__(
        self,
        vllm_base_url: str = VLLM_BASE_URL,
        vllm_model_name: str = VLLM_MODEL_NAME,
        trocr_model: str = TROCR_MODEL,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        print("=" * 55)
        print("  Hierarchical OCR Pipeline  v2")
        print("=" * 55)
        self.vlm = VLLMClient(base_url=vllm_base_url, model_name=vllm_model_name)
        self.ocr = TrOCRExtractor(model_name=trocr_model)
        self.alpha = confidence_threshold
        print(f"\nPipeline ready.  α={self.alpha}\n")

    # ------------------------------------------------------------------ #

    def process_document(self, image_path: str) -> str:
        """
        Run the full 4-stage pipeline on a document image.
        Returns the final corrected Markdown transcription.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Disable PIL's DecompressionBomb safety measure for extremely high-res PDFs
        Image.MAX_IMAGE_PIXELS = None

        image = Image.open(image_path).convert("RGB")
        w, h = image.size

        # Downscale massive images before VLM so it doesn't hang or run out of VRAM
        MAX_DIMENSION = 2500
        if max(w, h) > MAX_DIMENSION:
            scale = MAX_DIMENSION / float(max(w, h))
            new_w, new_h = int(w * scale), int(h * scale)
            
            # Using LANCZOS ensures the text stays as sharp as possible when downscaling
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
            print(f"Input: {image_path}  [Resized from {w}×{h} px  →  {new_w}×{new_h} px]\n")
        else:
            print(f"Input: {image_path}  [{w}×{h} px]\n")

        # ── Stage 1 ── Structural Perception ──────────────────────────── #
        self._banner(1, "Structural Perception  (VLM)")
        layout_desc = self.vlm.analyze_layout(image)
        print(f"Layout schema:\n{layout_desc}\n")

        has_visual = any(kw in layout_desc.lower() for kw in VISUAL_KEYWORDS)

        # ── Stage 2 ── Adaptive Extraction ────────────────────────────── #
        self._banner(2, "Text Extraction  (TrOCR)")
        trocr_result = self.ocr.extract(image)
        raw_text: str = trocr_result["text"]
        trocr_conf: float = trocr_result["confidence"]
        print(f"TrOCR confidence : {trocr_conf:.3f}")
        print(f"Characters       : {len(raw_text)}\n")

        # Stage 2b — visual branch (tables / figures)
        visual_content = None
        if has_visual:
            self._banner("2b", "Visual Content Extraction  (VLM)")
            visual_content = self.vlm.extract_visual_content(
                image, region_hint="table or figure"
            )
            print(f"Visual content : {len(visual_content)} chars\n")

        # ── Stage 3 ── Confidence-Gated Verification ───────────────────── #
        self._banner(3, "Confidence Verification  (VLM)")
        verification = self.vlm.verify_ocr(image, raw_text)
        vlm_score: float = float(verification.get("score", 0.0))
        flagged_spans: list = verification.get("flagged_spans", [])
        notes: str = verification.get("notes", "")

        print(f"VLM score        : {vlm_score:.3f}")
        print(f"Flagged spans    : {flagged_spans}")
        print(f"Notes            : {notes}")

        composite = (trocr_conf + vlm_score) / 2.0
        print(f"\nComposite score  : {composite:.3f}  (α={self.alpha})")

        if composite < self.alpha:
            print("⚠  Below threshold — re-extracting with contrast enhancement …")
            enhanced = self.ocr.extract_enhanced(
                image,
                contrast_factor=ENHANCE_CONTRAST_FACTOR,
                rotation_deg=ENHANCE_ROTATION_DEG,
            )
            if enhanced["confidence"] > trocr_conf:
                raw_text = enhanced["text"]
                print(f"   Enhanced conf  : {enhanced['confidence']:.3f}  ✓ improvement\n")
            else:
                print(
                    f"   Enhanced conf  : {enhanced['confidence']:.3f}  "
                    "— no improvement, keeping original\n"
                )
        else:
            print("✓  Confidence sufficient.\n")

        # ── Stage 4 ── Semantic Correction & Markdown Assembly ─────────── #
        self._banner(4, "Correction & Markdown Assembly  (VLM)")
        final_markdown = self.vlm.correct_and_assemble(
            image=image,
            layout_description=layout_desc,
            trocr_text=raw_text,
            flagged_spans=flagged_spans,
            visual_content=visual_content,
        )

        print("Pipeline complete.\n")
        return final_markdown

    

    def process_batch(
        self,
        input_path: str,
        output_dir: str = "transcriptions",
        dpi: int = 200,
        max_pages: int = None,
        combined_filename: str = "full_document.md",
    ) -> list[dict]:
        """
        Process a PDF, a directory of images, or a single image file.

        For each page:
          • Runs the full 4-stage pipeline.
          • Saves a Markdown file:  <output_dir>/page_<N>.md

        After all pages:
          • Saves a combined file: <output_dir>/<combined_filename>

        Returns
        -------
        List of result dicts:
            {
                "page_num":    int,
                "source":      str,   # original file path
                "markdown":    str,   # pipeline output
                "output_file": str,   # saved .md path
            }
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        pages = load_document(input_path, dpi=dpi, max_pages=max_pages)
        total = len(pages)
        print(f"Batch mode: {total} page(s) → output dir: {out}\n")

        results = []
        all_markdown = []

        for page in pages:
            n = page["page_num"]
            print(f"{'='*55}")
            print(f"  Page {n}/{total}  ←  {Path(page['source']).name}")
            print(f"{'='*55}")

            # Save image temporarily so process_document can open it
            tmp_img_path = str(out / f"_tmp_page_{n}.jpg")
            page["image"].save(tmp_img_path, format="JPEG", quality=92)

            try:
                markdown = self.process_document(tmp_img_path)
            finally:
                # Always clean up temp file
                if os.path.exists(tmp_img_path):
                    os.remove(tmp_img_path)

            # Save per-page .md
            page_md_path = out / f"page_{n:03d}.md"
            page_md_path.write_text(
                f"# Page {n}\n\n{markdown}\n",
                encoding="utf-8"
            )
            print(f"  ✓ Saved: {page_md_path}\n")

            all_markdown.append(f"# Page {n}\n\n{markdown}")
            results.append({
                "page_num":    n,
                "source":      page["source"],
                "markdown":    markdown,
                "output_file": str(page_md_path),
            })

        # Save combined document
        combined_path = out / combined_filename
        combined_path.write_text(
            "\n\n---\n\n".join(all_markdown),
            encoding="utf-8"
        )
        print(f"{'='*55}")
        print(f"Batch complete.  {total} page(s) processed.")
        print(f"Combined output : {combined_path}")
        print(f"{'='*55}\n")

        return results

    # ------------------------------------------------------------------ #
    # Utilities                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _banner(stage, label: str) -> None:
        print(f"── Stage {stage}/4  {label} ──")




if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Hierarchical Multi-Role OCR Pipeline  v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image
  python pipeline.py document.jpg

  # Multi-page PDF  →  saves page_001.md … + full_document.md
  python pipeline.py report.pdf --output-dir out/

  # Directory of images
  python pipeline.py scans/ --output-dir out/ --max-pages 10
""",
    )
    parser.add_argument(
        "input_path",
        help="Path to an image file, a PDF, or a directory of images",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="transcriptions",
        help="Directory to save per-page .md files and combined output (default: transcriptions/)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Rasterisation DPI for PDFs (default: 200)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Process only the first N pages (default: all)",
    )
    parser.add_argument(
        "--vllm-url",
        default=VLLM_BASE_URL,
        help=f"Base URL of the vLLM endpoint (default: {VLLM_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        default=VLLM_MODEL_NAME,
        help=f"vLLM model name (default: {VLLM_MODEL_NAME})",
    )
    parser.add_argument(
        "--trocr-model",
        default=TROCR_MODEL,
        help=f"HuggingFace TrOCR model name (default: {TROCR_MODEL})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Composite confidence threshold α (default 0.75)",
    )
    args = parser.parse_args()

    pipeline = AgenticOCRPipeline(
        vllm_base_url=args.vllm_url,
        vllm_model_name=args.model,
        trocr_model=args.trocr_model,
        confidence_threshold=args.threshold,
    )

    input_path = Path(args.input_path)
    is_single_image = (
        input_path.is_file()
        and input_path.suffix.lower() not in (".pdf",)
        and not input_path.is_dir()
    )

    if is_single_image and args.output_dir == "transcriptions" and args.max_pages is None:
        # Simple single-image mode: just print to stdout
        result = pipeline.process_document(str(input_path))
        print("\n" + "=" * 55)
        print("  FINAL OCR OUTPUT")
        print("=" * 55 + "\n")
        print(result)
    else:
        # Batch mode: PDF, directory, or explicitly routed single image
        pipeline.process_batch(
            str(input_path),
            output_dir=args.output_dir,
            dpi=args.dpi,
            max_pages=args.max_pages,
        )
