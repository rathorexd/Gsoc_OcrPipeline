"""
document_loader.py
==================
Converts PDFs or directories of images into ordered lists of PIL Images
for batch processing by AgenticOCRPipeline.

Supported inputs
----------------
• Single PDF            →  one PIL Image per page
• Single image file     →  list with one image
• Directory             →  all images found (sorted), one per item

Dependencies
------------
• pdf2image   (pip install pdf2image)
• poppler     (system package — see below)

Installing poppler on JupyterHub (Linux):
    conda install -c conda-forge poppler
  or
    sudo apt-get install poppler-utils

On Windows (local dev only):
    Download from https://github.com/oscarmarinmiro/poppler-windows
    and add the bin/ folder to PATH.
"""

import os
from pathlib import Path
from typing import Union
from PIL import Image

# Lazy import so the module doesn't crash if pdf2image isn't installed
# and the user only processes images.
try:
    from pdf2image import convert_from_path
    _PDF2IMAGE_AVAILABLE = True
except ImportError:
    _PDF2IMAGE_AVAILABLE = False


# Recognised image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


# ─────────────────────────────────────────────────────────────────────────── #

def load_document(
    path: Union[str, Path],
    dpi: int = 200,
    max_pages: int = None,
) -> list[dict]:
    """
    Load a PDF, an image file, or a directory of images.

    Returns
    -------
    List of page dicts:
        {
            "page_num":  int,         # 1-indexed
            "source":    str,         # original file path
            "image":     PIL.Image
        }

    Parameters
    ----------
    path      : path to PDF, image file, or directory
    dpi       : rasterisation DPI for PDFs (200 is a good balance)
    max_pages : if set, only load the first N pages (useful for testing)
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    if path.is_dir():
        return _load_directory(path, max_pages=max_pages)

    ext = path.suffix.lower()

    if ext == ".pdf":
        return _load_pdf(path, dpi=dpi, max_pages=max_pages)

    if ext in IMAGE_EXTENSIONS:
        img = Image.open(path).convert("RGB")
        return [{"page_num": 1, "source": str(path), "image": img}]

    raise ValueError(
        f"Unsupported file type '{ext}'. "
        f"Supported: PDF or {sorted(IMAGE_EXTENSIONS)}"
    )


def _load_pdf(pdf_path: Path, dpi: int, max_pages: int) -> list[dict]:
    if not _PDF2IMAGE_AVAILABLE:
        raise ImportError(
            "pdf2image is required for PDF support.\n"
            "Install it with:  pip install pdf2image\n"
            "Then install poppler:  conda install -c conda-forge poppler"
        )

    print(f"Converting PDF → images  (dpi={dpi}): {pdf_path}")
    kwargs = {}
    if max_pages:
        kwargs["last_page"] = max_pages

    pil_images = convert_from_path(str(pdf_path), dpi=dpi, **kwargs)
    print(f"  {len(pil_images)} page(s) loaded.\n")

    return [
        {"page_num": i + 1, "source": str(pdf_path), "image": img.convert("RGB")}
        for i, img in enumerate(pil_images)
    ]


def _load_directory(dir_path: Path, max_pages: int) -> list[dict]:
    image_files = sorted(
        p for p in dir_path.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise FileNotFoundError(f"No image files found in: {dir_path}")

    if max_pages:
        image_files = image_files[:max_pages]

    print(f"Loading {len(image_files)} image(s) from directory: {dir_path}\n")
    pages = []
    for i, f in enumerate(image_files):
        pages.append({
            "page_num": i + 1,
            "source": str(f),
            "image": Image.open(f).convert("RGB"),
        })
    return pages
