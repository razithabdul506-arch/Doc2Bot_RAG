from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List


def _clean_unicode(text: str) -> str:
    # Normalize compatibility forms carefully while keeping Greek/math symbols intact
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\uf0b7", "•").replace("\u2022", "•")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def normalize_text_blocks(raw_blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Clean text blocks, split oversized Word-grouped blocks into paragraphs where
    appropriate, and stitch sentences broken across page boundaries.
    """
    normalized: List[Dict[str, Any]] = []

    for blk in raw_blocks:
        text = _clean_unicode(blk.get("text", ""))
        if not text:
            continue

        # Stitch sentence broken across consecutive pages (ends without .!?: and next starts lowercase)
        if (
            normalized
            and not blk.get("is_heading")
            and not normalized[-1].get("is_heading")
            and blk["page"] == normalized[-1]["page_end"] + 1
            and normalized[-1]["section"] == blk.get("section")
            and normalized[-1]["text"]
            and normalized[-1]["text"][-1] not in ".!?:;)"
            and text[0].islower()
        ):
            normalized[-1]["text"] = normalized[-1]["text"] + " " + text
            normalized[-1]["page_end"] = blk["page"]
            continue

        normalized.append(
            {
                "block_id": blk["block_id"],
                "doc_id": blk["doc_id"],
                "page_start": blk["page"],
                "page_end": blk["page"],
                "section": _clean_unicode(blk.get("section", "General")),
                "is_heading": bool(blk.get("is_heading", False)),
                "content_type": blk.get("content_type", "text"),
                "text": text,
            }
        )

    return normalized