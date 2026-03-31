# GSoC Open-Source Hierarchical OCR Pipeline  v2

End-to-end 4-stage document OCR pipeline for **historical Spanish handwritten documents**.
Runs on a JupyterHub GPU with a single vLLM endpoint — no dual-server complexity.
Supports single images, multi-page PDFs, and directories of scans.

---

## Architecture

```
Stage 1  Qwen2-VL   →  Structural layout description (no bboxes)
Stage 2  TrOCR      →  Line-segmented full-image text extraction
         Qwen2-VL   →  Tables / figures (conditional)
Stage 3  Qwen2-VL   →  Confidence verification + flagging weak spans (α=0.75)
Stage 4  Qwen2-VL   →  Semantic correction + Markdown assembly
```

All Qwen2-VL roles share one `Qwen/Qwen2-VL-2B-Instruct` endpoint.

---

## Setup on JupyterHub

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Poppler (required for PDF support)

```bash
# On JupyterHub / Linux (recommended)
conda install -c conda-forge poppler

# Alternative (apt)
sudo apt-get install poppler-utils
```

> **Image-only workflows** (no PDF) do not need Poppler.

### 3. Start the vLLM server (Terminal tab 1)

```bash
bash start_vllm.sh
```

Or manually:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-VL-2B-Instruct \
    --port 8000 \
    --gpu-memory-utilization 0.6 \
    --max-model-len 4096
```

> `--gpu-memory-utilization 0.6` leaves VRAM headroom for TrOCR running in-process.

### 4. Verify imports (Terminal tab 2)

```bash
python smoke_test.py --quick   # fast: skips model download (~500 MB)
python smoke_test.py           # full: includes TrOCR load test
```

---

## Running the Pipeline

### Single image → stdout

```bash
python pipeline.py document.jpg
```

### Multi-page PDF → per-page .md files + combined output

```bash
python pipeline.py report.pdf --output-dir transcriptions/
# Creates: transcriptions/page_001.md … page_N.md + full_document.md
```

### Directory of scans → batch

```bash
python pipeline.py scans/ --output-dir out/ --max-pages 10
```

### Python API

```python
from pipeline import AgenticOCRPipeline

pipeline = AgenticOCRPipeline()

# Single image
md = pipeline.process_document("page.jpg")

# PDF or directory
results = pipeline.process_batch(
    "document.pdf",
    output_dir="transcriptions/",
    dpi=200,            # PDF rasterisation quality
    max_pages=None,     # None = all pages
)
# results[i] = {"page_num", "source", "markdown", "output_file"}
```

---

## Configuration

Edit `config.py` or set environment variables:

| Variable | Default | Notes |
|---|---|---|
| `VLLM_BASE_URL` | `http://localhost:8000/v1` | vLLM server URL |
| `VLLM_MODEL_NAME` | `Qwen/Qwen2-VL-2B-Instruct` | Model served by vLLM |
| `TROCR_MODEL` | `trocr-base-printed` | See variants below |
| `CONFIDENCE_THRESHOLD` | `0.75` | α — re-extraction gate |

Copy `.env.example` → `.env` and set values there.

### TrOCR model variants

| Model | Best for |
|---|---|
| `microsoft/trocr-base-printed` | Printed text, clean documents |
| `microsoft/trocr-large-handwritten` | Handwritten / cursive (recommended for historical docs) |

---

## Evaluation

```bash
python evaluation/evaluator.py \
    --predictions evaluation/predictions.txt \
    --references  evaluation/references.txt \
    --output      evaluation/results.json
```

See [`evaluation/results.md`](evaluation/results.md) for benchmark results.

---

## File Map

```
pipeline.py          — 4-stage orchestrator + batch/PDF support
vllm_client.py       — 4 VLM role methods (Stages 1, 2b, 3, 4)
ocr_extractor.py     — TrOCR + horizontal-projection line segmentation
document_loader.py   — PDF / image / directory → list of PIL Images
config.py            — All settings (env-var overrideable)
smoke_test.py        — Import + sanity checks
start_vllm.sh        — vLLM server startup script
requirements.txt     — Python dependencies
demo.ipynb           — Interactive notebook
.env.example         — Environment variable template
evaluation/
  evaluator.py       — WER/CER evaluator
  results.md         — Benchmark results table
```
