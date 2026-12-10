from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import pymupdf
from PIL import Image

from app.config import settings

logger = logging.getLogger("ogmp_rag.ocr")

try:
    import pytesseract

    if Path(settings.tesseract_cmd).exists():
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    _TESSERACT_IMPORTED = True
except Exception:
    pytesseract = None
    _TESSERACT_IMPORTED = False


def is_tesseract_available() -> bool:
    if not _TESSERACT_IMPORTED or pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_image_file(image_path: Path) -> Dict[str, Any]:
    """Run Tesseract OCR on an image file and return text + average confidence."""
    if not is_tesseract_available():
        return {"text": "", "confidence": None, "status": "tesseract_unavailable"}

    with Image.open(image_path) as img:
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        words = []
        confs = []
        for txt, conf in zip(data["text"], data["conf"]):
            cleaned = (txt or "").strip()
            if cleaned:
                words.append(cleaned)
                try:
                    c = float(conf)
                    if c >= 0:
                        confs.append(c)
                except ValueError:
                    pass

        avg_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
        return {
            "text": " ".join(words),
            "confidence": avg_conf,
            "status": "ok",
        }


def ocr_pdf_page(pdf_path: Path, page_number: int, dpi: int = 250) -> Dict[str, Any]:
    """Render a single 1-indexed PDF page to PNG in memory and run OCR."""
    if not is_tesseract_available():
        logger.warning(
            "Tesseract unavailable; skipping OCR for %s page %d",
            pdf_path.name,
            page_number,
        )
        return {"text": "", "confidence": None, "status": "tesseract_unavailable"}

    with pymupdf.open(pdf_path) as doc:
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words = [w.strip() for w in data["text"] if (w or "").strip()]
    confs = [float(c) for c in data["conf"] if str(c).lstrip("-").isdigit() and float(c) >= 0]
    avg_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return {"text": " ".join(words), "confidence": avg_conf, "status": "ok"}