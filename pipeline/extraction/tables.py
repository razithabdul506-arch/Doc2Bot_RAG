from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pdfplumber


CAPTION_RE = re.compile(
    r"^\s*(Table|Exhibit|Schedule)\s+[A-Za-z0-9.\-]+[:\-\s].*", re.IGNORECASE
)
FOOTNOTE_RE = re.compile(r"^\s*([A-Z]|[a-z]|\*|Note:)\s+\S+")


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def _find_table_caption(page: pdfplumber.page.Page, bbox: Tuple[float, float, float, float]) -> str | None:
    """Look directly above a table bounding box for a Table/Exhibit title."""
    x0, top, x1, _ = bbox
    search_top = max(0.0, top - 65.0)
    crop = page.within_bbox((0, search_top, page.width, top + 2.0))
    text = (crop.extract_text() or "").strip()
    if not text:
        return None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Check from bottom-most line upward (closest to table)
    for i in range(len(lines) - 1, -1, -1):
        if CAPTION_RE.match(lines[i]):
            return " ".join(lines[i:])
    return None


def _find_table_footnotes(page: pdfplumber.page.Page, bbox: Tuple[float, float, float, float]) -> List[str]:
    """Capture lettered or 'Note:' footnotes immediately below the table border."""
    _, _, _, bottom = bbox
    search_bottom = min(page.height - 55.0, bottom + 75.0)
    if search_bottom <= bottom + 5:
        return []
    crop = page.within_bbox((0, bottom - 1.0, page.width, search_bottom))
    text = (crop.extract_text() or "").strip()
    if not text:
        return []
    notes: List[str] = []
    for ln in [l.strip() for l in text.splitlines() if l.strip()]:
        if FOOTNOTE_RE.match(ln) or (notes and not ln[0].isupper()):
            notes.append(ln)
        elif notes:
            break
    return notes


def _score_table(rows: List[List[str]]) -> Dict[str, Any]:
    """Generalized structural quality check (keeps blank templates, rejects prose boxes)."""
    num_rows = len(rows)
    num_cols = max((len(r) for r in rows), default=0)
    total_cells = num_rows * num_cols
    non_empty = sum(1 for r in rows for c in r if c.strip())
    occupancy = round(non_empty / total_cells, 3) if total_cells else 0.0

    # Check if header row is populated while body rows are intentionally blank (survey form)
    header_non_empty = sum(1 for c in rows[0] if c.strip()) if num_rows >= 1 else 0
    body_non_empty = (
        sum(1 for r in rows[1:] for c in r if c.strip()) if num_rows >= 2 else 0
    )

    if num_cols < 2 or num_rows < 2:
        status = "rejected"
        reason = "fewer_than_2x2"
    elif num_cols >= 3 and header_non_empty >= 3 and body_non_empty == 0:
        status = "template_table"
        reason = "populated_header_blank_template_rows"
    elif non_empty < 3 or occupancy < 0.2:
        status = "rejected"
        reason = "low_cell_occupancy"
    else:
        avg_cell_len = sum(len(c) for r in rows for c in r if c.strip()) / max(non_empty, 1)
        if num_cols == 2 and num_rows == 2 and avg_cell_len > 250:
            status = "needs_review"
            reason = "possible_prose_box"
        else:
            status = "accepted"
            reason = "valid_grid"

    return {
        "num_rows": num_rows,
        "num_cols": num_cols,
        "non_empty_cells": non_empty,
        "occupancy": occupancy,
        "status": status,
        "reason": reason,
    }


def extract_tables_from_pdf(pdf_path: Path, doc_id: str) -> Dict[str, Any]:
    """
    Extract raw tables using pdfplumber line-based detection.
    Returns:
      - tables: list of raw table dicts (never mutated by normalization)
      - page_table_bboxes: {page_num: [[x0, y0, x1, y1], ...]} for masking prose/figures
    """
    tables: List[Dict[str, Any]] = []
    page_table_bboxes: Dict[int, List[List[float]]] = {}
    table_seq = 0

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            detected = page.find_tables(
                table_settings={
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                    "snap_tolerance": 3,
                    "join_tolerance": 3,
                }
            )
            page_bboxes: List[List[float]] = []

            for tbl in detected:
                raw_matrix = tbl.extract() or []
                cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_matrix]
                quality = _score_table(cleaned_rows)
                bbox = [round(float(v), 2) for v in tbl.bbox]

                if quality["status"] == "rejected":
                    continue

                table_seq += 1
                table_id = f"{doc_id}_P{page_idx:03d}_TBL{table_seq:03d}"
                page_bboxes.append(bbox)

                # Store column x-boundaries to enable generalized cross-page stitching in Phase 3
                col_edges = sorted(
                    {round(float(cell[0]), 1) for cell in tbl.cells if cell}
                    | {round(float(cell[2]), 1) for cell in tbl.cells if cell}
                )

                tables.append(
                    {
                        "table_id": table_id,
                        "doc_id": doc_id,
                        "page": page_idx,
                        "bbox": bbox,
                        "page_height": round(float(page.height), 2),
                        "col_edges": col_edges,
                        "caption": _find_table_caption(page, tbl.bbox),
                        "footnotes": _find_table_footnotes(page, tbl.bbox),
                        "raw_rows": cleaned_rows,
                        "quality": quality,
                    }
                )

            if page_bboxes:
                page_table_bboxes[page_idx] = page_bboxes

    return {"tables": tables, "page_table_bboxes": page_table_bboxes}