from __future__ import annotations

from typing import Any, Dict, List

from pipeline.chunking.text_chunkers import count_tokens


def _records_to_markdown(cols: List[str], records: List[Dict[str, str]]) -> str:
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for rec in records:
        vals = [str(rec.get(c, "")).replace("\n", " ").replace("|", "\\|") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def chunk_tables(
    doc_data: Dict[str, Any],
    max_rows_per_chunk: int = 12,
) -> List[Dict[str, Any]]:
    """
    Table-aware chunker:
      - Keeps <=12-row tables intact as one Markdown chunk.
      - Splits larger tables into row groups while repeating headers, caption & footnotes.
      - Preserves blank template tables as schema-summary chunks.
    """
    doc_id = doc_data["doc_id"]
    filename = doc_data["filename"]
    chunks: List[Dict[str, Any]] = []
    seq = 0

    for tbl in doc_data.get("tables", []):
        caption = tbl.get("caption") or f"Table ({tbl['table_id']})"
        footnotes = tbl.get("footnotes") or []
        fn_block = ("\nFootnotes:\n" + "\n".join(footnotes)) if footnotes else ""
        pages = tbl.get("pages", [1])

        if tbl.get("is_template"):
            seq += 1
            headers = tbl.get("headers", [])
            txt = (
                f"[TABLE TEMPLATE] {caption}\n"
                f"Blank template / survey form with columns: {', '.join(headers)}.{fn_block}"
            )
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_TBL_{seq:04d}",
                    "doc_id": doc_id,
                    "filename": filename,
                    "strategy": "table_aware",
                    "content_type": "table",
                    "page_start": min(pages),
                    "page_end": max(pages),
                    "section": caption,
                    "token_count": count_tokens(txt),
                    "char_count": len(txt),
                    "overlap_tokens": 0,
                    "text": txt,
                    "table_id": tbl["table_id"],
                    "image_id": None,
                    "image_path": None,
                }
            )
            continue

        records = tbl.get("records", [])
        if not records:
            continue
        cols = list(records[0].keys())

        for start in range(0, len(records), max_rows_per_chunk):
            sub_recs = records[start : start + max_rows_per_chunk]
            part_note = (
                f" (rows {start+1}-{start+len(sub_recs)} of {len(records)})"
                if len(records) > max_rows_per_chunk
                else ""
            )
            md = _records_to_markdown(cols, sub_recs)
            txt = f"[TABLE] {caption}{part_note}\n{md}{fn_block}"
            seq += 1
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_TBL_{seq:04d}",
                    "doc_id": doc_id,
                    "filename": filename,
                    "strategy": "table_aware",
                    "content_type": "table",
                    "page_start": min(pages),
                    "page_end": max(pages),
                    "section": caption,
                    "token_count": count_tokens(txt),
                    "char_count": len(txt),
                    "overlap_tokens": 0,
                    "text": txt,
                    "table_id": tbl["table_id"],
                    "image_id": None,
                    "image_path": None,
                }
            )

    return chunks


def chunk_figures(doc_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Image-aware chunker linking captions, Gemini Vision descriptions, and OCR text."""
    doc_id = doc_data["doc_id"]
    filename = doc_data["filename"]
    chunks: List[Dict[str, Any]] = []
    seq = 0

    for fig in doc_data.get("figures", []):
        caption = fig.get("caption") or f"Figure on page {fig['page']}"
        desc = fig.get("description") or ""
        ocr = fig.get("ocr_text") or ""

        parts = [f"[FIGURE] {caption} (Page {fig['page']})"]
        if desc:
            parts.append(f"Visual Description: {desc}")
        if ocr:
            parts.append(f"Extracted Diagram Labels: {ocr[:600]}")

        txt = "\n".join(parts)
        seq += 1
        chunks.append(
            {
                "chunk_id": f"{doc_id}_IMG_{seq:04d}",
                "doc_id": doc_id,
                "filename": filename,
                "strategy": "image_aware",
                "content_type": "image",
                "page_start": fig["page"],
                "page_end": fig["page"],
                "section": caption,
                "token_count": count_tokens(txt),
                "char_count": len(txt),
                "overlap_tokens": 0,
                "text": txt,
                "table_id": None,
                "image_id": fig["image_id"],
                "image_path": fig["image_path"],
            }
        )

    return chunks