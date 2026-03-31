import base64
import json
import re
from io import BytesIO
from typing import Optional
from openai import OpenAI
from PIL import Image
from config import (
    VLLM_BASE_URL,
    VLLM_MODEL_NAME,
    STAGE1_MAX_TOKENS,
    STAGE2_MAX_TOKENS,
    STAGE3_MAX_TOKENS,
    STAGE4_MAX_TOKENS,
)


class VLLMClient:
    """
    Wraps a locally-hosted Qwen2-VL-2B-Instruct vLLM endpoint.
    Exposes 4 prompt-specialised inference roles — one per pipeline stage.

    All roles share the same model endpoint; no dual-server setup required.
    """

    def __init__(
        self,
        base_url: str = VLLM_BASE_URL,
        model_name: str = VLLM_MODEL_NAME,
    ):
        # We add a 60 second timeout so the python script crashes loudly with an 
        # error if the vLLM server locks up, instead of hanging silently forever.
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=60.0)
        self.model = model_name
        print(f"VLLMClient connected → {base_url}  model={model_name}")

    

    def _encode(self, image: Image.Image) -> str:
        """
        PIL Image → base-64 data URI (JPEG).
        
        Dynamically limits the image resolution so that the total number of
        visual tokens stays safely underneath the vLLM --max-model-len (4096).
        """
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        w, h = image.size
        # Aggressively downscale to 1024px maximum dimension for the VLM.
        # This keeps the VLM fully occupied with reading structure (fast & 
        # minimal memory footprint) while leaving exact OCR to TrOCR.
        max_dim = 1024
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            new_w, new_h = int(w * scale), int(h * scale)
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        buf = BytesIO()
        image.save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def _chat(
        self,
        messages: list,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content.strip()

    def _image_message(self, image: Image.Image, text: str) -> dict:
        """Convenience: build a user turn with text + image."""
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": self._encode(image)}},
            ],
        }

    

    def analyze_layout(self, image: Image.Image) -> str:
        """
        Stage 1: Describe the document's structural layout.
        Returns a plain-text schema — no bounding boxes needed.
        Used downstream by Stage 4 to guide Markdown assembly.
        """
        prompt = (
            "You are a document layout analyst specialising in historical manuscripts.\n"
            "Examine this document image and describe its structural layout.\n"
            "Identify the reading order and categorise each visible region as one of:\n"
            "  paragraph | header | table | figure | caption | marginalia | signature | seal\n\n"
            "Rules:\n"
            "• Do NOT transcribe all the text verbatim — describe structure only.\n"
            "• Use concise bullet points, one per identified region.\n"
            "• Include approximate position: top/middle/bottom, left/centre/right.\n"
            "• Note language or script style if evident (e.g. cursive, printed, mixed)."
        )
        return self._chat(
            messages=[self._image_message(image, prompt)],
            max_tokens=STAGE1_MAX_TOKENS,
            temperature=0.2,
        )

    

    def extract_visual_content(
        self, image: Image.Image, region_hint: str = "table"
    ) -> str:
        """
        Stage 2 (visual branch): Extract structured content from tables or figures.
        Only called when Stage 1 detects visual/structured elements in the document.
        """
        prompt = (
            f"This document contains a {region_hint}.\n"
            "Extract all information from it faithfully:\n"
            "• For tables → reproduce as a Markdown table, preserving row/column structure.\n"
            "• For figures → write a concise description plus any text embedded inside.\n"
            "Preserve the original language and historical spelling exactly."
        )
        return self._chat(
            messages=[self._image_message(image, prompt)],
            max_tokens=STAGE2_MAX_TOKENS,
            temperature=0.1,
        )

 
    def verify_ocr(self, image: Image.Image, trocr_text: str) -> dict:
        
        prompt = (
            "You are a quality-control auditor for an OCR pipeline targeting "
            "historical handwritten documents.\n\n"
            "You are given:\n"
            "  1. The original document image.\n"
            "  2. The text extracted by a TrOCR model.\n\n"
            "Your task:\n"
            "  1. Score the overall OCR quality: 0.0 = completely wrong, 1.0 = perfect.\n"
            "  2. List up to 5 specific text spans that look incorrect or hallucinated.\n"
            "  3. Write a one-sentence note explaining the dominant error type.\n\n"
            "IMPORTANT: Respond with ONLY valid JSON — no markdown fences, no extra text.\n"
            "Format exactly:\n"
            '{"score": 0.85, "flagged_spans": ["span1", "span2"], "notes": "..."}\n\n'
            f"OCR text to evaluate:\n{trocr_text}"
        )
        raw = self._chat(
            messages=[self._image_message(image, prompt)],
            max_tokens=STAGE3_MAX_TOKENS,
            temperature=0.0,
        )

        # Safely parse — strip any accidental markdown fences
        try:
            clean = re.sub(r"```[a-z]*\n?", "", raw).strip().strip("`")
            return json.loads(clean)
        except (json.JSONDecodeError, ValueError):
            # Degrade gracefully: flag as medium confidence, pass the raw note
            return {
                "score": 0.5,
                "flagged_spans": [],
                "notes": raw[:300],
            }

  

    def correct_and_assemble(
        self,
        image: Image.Image,
        layout_description: str,
        trocr_text: str,
        flagged_spans: list,
        visual_content: Optional[str] = None,
    ) -> str:
        """
        Stage 4: Semantic correction + Markdown assembly.
        """
        flagged_section = ""
        if flagged_spans:
            spans_fmt = "\n".join(f"  • {s}" for s in flagged_spans)
            flagged_section = (
                "\n\n### Flagged Spans (priority corrections)\n"
                "The following OCR spans have been identified as likely errors.\n"
                "Correct or reconstruct them by cross-referencing the image:\n"
                + spans_fmt
            )

        visual_section = ""
        if visual_content:
            visual_section = (
                "\n\n### Extracted Visual Content (tables / figures)\n"
                + visual_content
            )

        system = (
            "You are an expert in Spanish Palaeography and historical text transcription.\n\n"
            "You will receive:\n"
            "  1. The original document image.\n"
            "  2. A structural layout description (Stage 1 output).\n"
            "  3. Raw OCR text, possibly containing errors (Stage 2 output).\n"
            "  4. Flagged erroneous spans to prioritise (Stage 3 output).\n"
            "  5. Extracted visual content if any tables/figures were found.\n\n"
            "Your tasks:\n"
            "  • Correct hallucinated or garbled characters using your knowledge of "
            "16th–19th century Spanish vocabulary, legal phrasing, and common "
            "abbreviations (e.g. 'Vm', 'Lexmo', 'nral', long-s misreads as 'f').\n"
            "  • PRESERVE historical spellings ('muger', 'dexado', 'traer') — "
            "do NOT modernise unless the text is clearly machine gibberish.\n"
            "  • Assemble the corrected transcription as clean Markdown that "
            "mirrors the reading order and region structure from the layout description.\n"
            "  • Insert any extracted visual content (tables/figures) at the "
            "appropriate position in the document flow."
        )

        user = (
            f"### Layout Description\n{layout_description}"
            f"\n\n### Raw OCR Text\n{trocr_text}"
            f"{flagged_section}"
            f"{visual_section}"
        )

        return self._chat(
            messages=[
                {"role": "system", "content": system},
                self._image_message(image, user),
            ],
            max_tokens=STAGE4_MAX_TOKENS,
            temperature=0.1,
        )
