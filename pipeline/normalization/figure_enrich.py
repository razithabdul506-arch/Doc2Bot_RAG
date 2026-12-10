from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List

from app.config import settings
from pipeline.extraction.ocr import is_tesseract_available, ocr_image_file
from pipeline.rag.gemini_client import GeminiKeyRotator

logger = logging.getLogger("ogmp_rag.figure_enrich")


def enrich_figures(
    raw_figures: List[Dict[str, Any]],
    gemini: GeminiKeyRotator | None,
    use_vlm: bool = True,
    pace_seconds: float = 0.8,
) -> List[Dict[str, Any]]:
    """Attach optional Tesseract OCR text and cached Gemini Vision descriptions."""
    enriched: List[Dict[str, Any]] = []
    tess_ok = is_tesseract_available()

    for fig in raw_figures:
        item = dict(fig)
        img_path = settings.project_root / fig["image_path"]

        if tess_ok and img_path.exists():
            ocr_res = ocr_image_file(img_path)
            item["ocr_text"] = ocr_res["text"] or None
            item["ocr_confidence"] = ocr_res["confidence"]
        else:
            item["ocr_text"] = None
            item["ocr_confidence"] = None

        if use_vlm and gemini and gemini.has_valid_keys and img_path.exists():
            try:
                was_cached = len(gemini._cache)
                desc = gemini.describe_image(img_path, caption=item.get("caption"))
                item["description"] = desc
                item["enrichment_status"] = "vlm_ok"
                # Only sleep if a live API call was actually made (not cache hit)
                if len(gemini._cache) > was_cached and pace_seconds > 0:
                    time.sleep(pace_seconds)
            except Exception as exc:
                logger.warning("VLM failed for %s: %s", fig["image_id"], exc)
                item["description"] = None
                item["enrichment_status"] = f"vlm_error: {exc}"
        else:
            item["description"] = None
            item["enrichment_status"] = "skipped_vlm"

        enriched.append(item)

    return enriched