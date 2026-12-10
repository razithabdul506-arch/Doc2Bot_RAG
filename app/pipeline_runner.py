from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

from app.config import settings
from pipeline.chunking.analytics import summarize_chunk_list
from pipeline.chunking.modality_chunkers import chunk_figures, chunk_tables
from pipeline.chunking.text_chunkers import chunk_fixed, chunk_recursive, chunk_semantic
from pipeline.extraction.figures import extract_figures_from_pdf
from pipeline.extraction.tables import extract_tables_from_pdf
from pipeline.extraction.text import extract_text_from_pdf
from pipeline.indexing.faiss_store import FaissVectorStore, get_embedder
from pipeline.ingestion.manifest import DocumentManifest
from pipeline.normalization.figure_enrich import enrich_figures
from pipeline.normalization.table_norm import normalize_tables
from pipeline.normalization.text_norm import normalize_text_blocks
from pipeline.rag.gemini_client import GeminiKeyRotator


def _append_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for obj in items:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def process_single_pdf(pdf_path: Path, use_vlm: bool = False) -> Dict[str, Any]:
    manifest = DocumentManifest()
    ingest_res = manifest.ingest_pdf(pdf_path)
    rec = ingest_res["record"]
    doc_id = rec["doc_id"]

    if ingest_res["action"] == "skipped_duplicate" and rec["status"] == "indexed":
        return {"action": "skipped_duplicate", "doc_id": doc_id, "filename": rec["filename"]}

    ocr_pages = json.loads(rec["ocr_pages_json"])

    # 1. Extract (tables -> figures -> text with table + figure masking)
    table_res = extract_tables_from_pdf(pdf_path, doc_id)
    figures = extract_figures_from_pdf(pdf_path, doc_id, table_res["page_table_bboxes"])
    page_fig_bboxes: dict[int, list[list[float]]] = {}
    for fig in figures:
        page_fig_bboxes.setdefault(fig["page"], []).append(fig["bbox"])
    text_res = extract_text_from_pdf(
        pdf_path,
        doc_id,
        table_res["page_table_bboxes"],
        ocr_pages,
        page_figure_bboxes=page_fig_bboxes,
    )

    raw_payload = {
        "doc_id": doc_id,
        "filename": rec["filename"],
        "page_count": rec["page_count"],
        "body_font_size": text_res["body_font_size"],
        "text_blocks": text_res["text_blocks"],
        "footnotes": text_res["footnotes"],
        "tables": table_res["tables"],
        "figures": figures,
    }
    (settings.extracted_dir / f"{doc_id}.json").write_text(
        json.dumps(raw_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest.update_status(doc_id, "extracted")

    # 2. Normalize
    norm_text = normalize_text_blocks(raw_payload["text_blocks"])
    norm_tbl_res = normalize_tables(raw_payload["tables"])
    gemini = GeminiKeyRotator() if use_vlm else None
    norm_figs = enrich_figures(raw_payload["figures"], gemini=gemini, use_vlm=use_vlm)

    norm_payload = {
        "doc_id": doc_id,
        "filename": rec["filename"],
        "page_count": rec["page_count"],
        "text_blocks": norm_text,
        "footnotes": raw_payload["footnotes"],
        "tables": norm_tbl_res["tables"],
        "figures": norm_figs,
        "qa_stats": norm_tbl_res["stats"],
    }
    (settings.normalized_dir / f"{doc_id}.json").write_text(
        json.dumps(norm_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest.update_status(doc_id, "normalized")

    # 3. Chunk across all strategies & modalities
    embedder = get_embedder()
    t0 = time.perf_counter()
    c_fix = chunk_fixed(norm_payload)
    dt_fix = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    c_rec = chunk_recursive(norm_payload)
    dt_rec = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    c_sem = chunk_semantic(norm_payload, embedder=embedder)
    dt_sem = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    c_tbl = chunk_tables(norm_payload)
    dt_tbl = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    c_img = chunk_figures(norm_payload)
    dt_img = (time.perf_counter() - t0) * 1000

    strategy_bundles = {
        "fixed": c_fix + c_tbl + c_img,
        "recursive": c_rec + c_tbl + c_img,
        "semantic": c_sem + c_tbl + c_img,
    }
    for strat, items in strategy_bundles.items():
        _append_jsonl(settings.chunks_dir / f"{strat}_chunks.jsonl", items)
        FaissVectorStore(strat).add_chunks(items)

    manifest.update_status(doc_id, "indexed")

    analytics_path = settings.reports_dir / "chunking_analytics.json"
    if analytics_path.exists():
        analytics = json.loads(analytics_path.read_text(encoding="utf-8"))
        analytics.setdefault("per_document", []).append(
            {
                "doc_id": doc_id,
                "filename": rec["filename"],
                "fixed": summarize_chunk_list(c_fix, dt_fix),
                "recursive": summarize_chunk_list(c_rec, dt_rec),
                "semantic": summarize_chunk_list(c_sem, dt_sem),
                "table": summarize_chunk_list(c_tbl, dt_tbl),
                "image": summarize_chunk_list(c_img, dt_img),
            }
        )
        analytics_path.write_text(
            json.dumps(analytics, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return {
        "action": "processed_and_indexed",
        "doc_id": doc_id,
        "filename": rec["filename"],
        "page_count": rec["page_count"],
        "chunks": {
            "fixed": len(c_fix),
            "recursive": len(c_rec),
            "semantic": len(c_sem),
            "table": len(c_tbl),
            "image": len(c_img),
        },
    }