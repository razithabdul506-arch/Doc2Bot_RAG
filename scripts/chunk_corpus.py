import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentence_transformers import SentenceTransformer

from app.config import settings
from pipeline.chunking.analytics import summarize_chunk_list
from pipeline.chunking.modality_chunkers import chunk_figures, chunk_tables
from pipeline.chunking.text_chunkers import chunk_fixed, chunk_recursive, chunk_semantic
from pipeline.ingestion.manifest import DocumentManifest
from pipeline.utils.logging_config import setup_logging


def _write_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for obj in items:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    logger = setup_logging(settings.log_level, settings.reports_dir / "pipeline.log")
    manifest = DocumentManifest()
    docs = manifest.list_documents()

    logger.info("Loading embedding model %s on CPU for semantic chunking...", settings.embedding_model)
    embedder = SentenceTransformer(settings.embedding_model, device="cpu")

    all_fixed, all_recursive, all_semantic = [], [], []
    all_tables, all_images = [], []
    per_doc_analytics = []

    t_fixed_total = t_rec_total = t_sem_total = t_tbl_total = t_img_total = 0.0

    for rec in docs:
        doc_id = rec["doc_id"]
        norm_path = settings.normalized_dir / f"{doc_id}.json"
        if not norm_path.exists():
            continue
        doc_data = json.loads(norm_path.read_text(encoding="utf-8"))

        t0 = time.perf_counter()
        c_fix = chunk_fixed(doc_data)
        dt_fix = (time.perf_counter() - t0) * 1000
        t_fixed_total += dt_fix

        t0 = time.perf_counter()
        c_rec = chunk_recursive(doc_data)
        dt_rec = (time.perf_counter() - t0) * 1000
        t_rec_total += dt_rec

        t0 = time.perf_counter()
        c_sem = chunk_semantic(doc_data, embedder=embedder)
        dt_sem = (time.perf_counter() - t0) * 1000
        t_sem_total += dt_sem

        t0 = time.perf_counter()
        c_tbl = chunk_tables(doc_data)
        dt_tbl = (time.perf_counter() - t0) * 1000
        t_tbl_total += dt_tbl

        t0 = time.perf_counter()
        c_img = chunk_figures(doc_data)
        dt_img = (time.perf_counter() - t0) * 1000
        t_img_total += dt_img

        all_fixed.extend(c_fix)
        all_recursive.extend(c_rec)
        all_semantic.extend(c_sem)
        all_tables.extend(c_tbl)
        all_images.extend(c_img)

        manifest.update_status(doc_id, "chunked")

        per_doc_analytics.append(
            {
                "doc_id": doc_id,
                "filename": doc_data["filename"],
                "fixed": summarize_chunk_list(c_fix, dt_fix),
                "recursive": summarize_chunk_list(c_rec, dt_rec),
                "semantic": summarize_chunk_list(c_sem, dt_sem),
                "table": summarize_chunk_list(c_tbl, dt_tbl),
                "image": summarize_chunk_list(c_img, dt_img),
            }
        )

        logger.info(
            "%s | %-36s | fix=%3d | rec=%3d | sem=%3d | tbl=%2d | img=%2d",
            doc_id,
            doc_data["filename"][:36],
            len(c_fix),
            len(c_rec),
            len(c_sem),
            len(c_tbl),
            len(c_img),
        )

    # Save strategy-specific combined corpora (text strategy + shared table & image chunks)
    _write_jsonl(settings.chunks_dir / "fixed_chunks.jsonl", all_fixed + all_tables + all_images)
    _write_jsonl(settings.chunks_dir / "recursive_chunks.jsonl", all_recursive + all_tables + all_images)
    _write_jsonl(settings.chunks_dir / "semantic_chunks.jsonl", all_semantic + all_tables + all_images)

    analytics = {
        "corpus_summary": {
            "fixed": summarize_chunk_list(all_fixed, t_fixed_total),
            "recursive": summarize_chunk_list(all_recursive, t_rec_total),
            "semantic": summarize_chunk_list(all_semantic, t_sem_total),
            "table": summarize_chunk_list(all_tables, t_tbl_total),
            "image": summarize_chunk_list(all_images, t_img_total),
        },
        "per_document": per_doc_analytics,
    }
    out_analytics = settings.reports_dir / "chunking_analytics.json"
    out_analytics.write_text(
        json.dumps(analytics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved chunking analytics to %s", out_analytics)


if __name__ == "__main__":
    main()