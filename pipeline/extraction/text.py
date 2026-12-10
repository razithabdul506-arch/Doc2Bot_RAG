from __future__ import annotations

import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

import pymupdf

from pipeline.extraction.ocr import ocr_pdf_page


PAGE_NUM_RE = re.compile(r"^\s*Page\s+\d+\s*(of\s+\d+)?\s*$", re.IGNORECASE)
FOOTNOTE_START_RE = re.compile(r"^\s*(\d{1,2}|[A-Z])\s+\S+")
FIG_CAPTION_RE = re.compile(
    r"^\s*(Figure|Fig\.|Exhibit)\s+[A-Za-z0-9.\-]+[:\-\s–].*", re.IGNORECASE
)


def _bbox_overlaps(a: List[float], b: List[float], margin: float = 2.0) -> bool:
    return not (
        a[2] < b[0] - margin
        or a[0] > b[2] + margin
        or a[3] < b[1] - margin
        or a[1] > b[3] + margin
    )


def _normalize_header_sig(text: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text).strip()).lower()


def _detect_repeating_chrome(doc: pymupdf.Document) -> Set[str]:
    if len(doc) < 3:
        return set()

    counts: Counter[str] = Counter()
    for page in doc:
        h = page.rect.height
        seen_on_page: Set[str] = set()
        for blk in page.get_text("dict").get("blocks", []):
            if blk.get("type") != 0:
                continue
            y0, y1 = blk["bbox"][1], blk["bbox"][3]
            if y1 <= h * 0.14 or y0 >= h * 0.88:
                txt = " ".join(
                    span["text"]
                    for line in blk.get("lines", [])
                    for span in line.get("spans", [])
                ).strip()
                if txt:
                    seen_on_page.add(_normalize_header_sig(txt))
        for sig in seen_on_page:
            counts[sig] += 1

    threshold = max(2, int(len(doc) * 0.5))
    return {sig for sig, cnt in counts.items() if cnt >= threshold}


def _estimate_body_font_size(doc: pymupdf.Document) -> float:
    sizes: List[float] = []
    for page in doc:
        for blk in page.get_text("dict").get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    if len(span.get("text", "").strip()) >= 15:
                        sizes.append(round(float(span["size"]), 1))
    return statistics.median(sizes) if sizes else 10.5


def _clean_block_text(raw: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", raw)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def extract_text_from_pdf(
    pdf_path: Path,
    doc_id: str,
    page_table_bboxes: Dict[int, List[List[float]]],
    ocr_pages: List[int],
    page_figure_bboxes: Dict[int, List[List[float]]] | None = None,
) -> Dict[str, Any]:
    text_blocks: List[Dict[str, Any]] = []
    footnotes: List[Dict[str, Any]] = []
    current_section = "Document Header"
    block_seq = 0

    with pymupdf.open(pdf_path) as doc:
        chrome_sigs = _detect_repeating_chrome(doc)
        body_font = _estimate_body_font_size(doc)

        for page_idx, page in enumerate(doc, start=1):
            h = page.rect.height
            t_bboxes = page_table_bboxes.get(page_idx, [])
            f_bboxes = (page_figure_bboxes or {}).get(page_idx, [])

            if page_idx in ocr_pages:
                ocr_res = ocr_pdf_page(pdf_path, page_idx)
                if ocr_res["text"]:
                    block_seq += 1
                    text_blocks.append(
                        {
                            "block_id": f"{doc_id}_P{page_idx:03d}_TXT{block_seq:04d}",
                            "doc_id": doc_id,
                            "page": page_idx,
                            "content_type": "ocr_text",
                            "section": current_section,
                            "is_heading": False,
                            "text": ocr_res["text"],
                            "bbox": [0.0, 0.0, round(page.rect.width, 2), round(h, 2)],
                            "ocr_confidence": ocr_res["confidence"],
                        }
                    )
                continue

            blocks = sorted(
                page.get_text("dict").get("blocks", []),
                key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)),
            )

            for blk in blocks:
                if blk.get("type") != 0:
                    continue
                bbox = [round(float(v), 2) for v in blk["bbox"]]

                if any(_bbox_overlaps(bbox, tb) for tb in t_bboxes):
                    continue
                if any(_bbox_overlaps(bbox, fb, margin=22.0) for fb in f_bboxes):
                    continue

                span_texts = []
                span_sizes = []
                bold_chars = 0
                total_chars = 0
                for line in blk.get("lines", []):
                    line_parts = []
                    for span in line.get("spans", []):
                        t = span.get("text", "")
                        if t:
                            line_parts.append(t)
                            span_sizes.append(float(span["size"]))
                            total_chars += len(t.strip())
                            if span.get("flags", 0) & 16:
                                bold_chars += len(t.strip())
                    if line_parts:
                        span_texts.append("".join(line_parts))

                cleaned = _clean_block_text("\n".join(span_texts))
                if not cleaned:
                    continue

                if PAGE_NUM_RE.match(cleaned):
                    continue
                if FIG_CAPTION_RE.match(cleaned) and len(cleaned) <= 200:
                    continue
                if (bbox[3] <= h * 0.14 or bbox[1] >= h * 0.88) and (
                    _normalize_header_sig(cleaned) in chrome_sigs
                ):
                    continue

                avg_size = sum(span_sizes) / len(span_sizes) if span_sizes else body_font
                is_bold = (bold_chars / max(total_chars, 1)) >= 0.6

                if bbox[1] >= h * 0.74 and avg_size <= body_font - 1.2 and FOOTNOTE_START_RE.match(cleaned):
                    footnotes.append(
                        {
                            "doc_id": doc_id,
                            "page": page_idx,
                            "text": cleaned,
                            "bbox": bbox,
                        }
                    )
                    continue

                is_heading = (
                    len(cleaned) <= 160
                    and (
                        avg_size >= body_font + 1.2
                        or (is_bold and avg_size >= body_font - 0.3 and not cleaned.endswith("."))
                    )
                )
                if is_heading:
                    current_section = cleaned

                block_seq += 1
                text_blocks.append(
                    {
                        "block_id": f"{doc_id}_P{page_idx:03d}_TXT{block_seq:04d}",
                        "doc_id": doc_id,
                        "page": page_idx,
                        "content_type": "text",
                        "section": current_section,
                        "is_heading": is_heading,
                        "font_size": round(avg_size, 1),
                        "text": cleaned,
                        "bbox": bbox,
                    }
                )

    return {
        "text_blocks": text_blocks,
        "footnotes": footnotes,
        "body_font_size": body_font,
    }