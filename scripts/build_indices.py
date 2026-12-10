import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from pipeline.indexing.faiss_store import FaissVectorStore
from pipeline.ingestion.manifest import DocumentManifest
from pipeline.utils.logging_config import setup_logging


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    logger = setup_logging(settings.log_level, settings.reports_dir / "pipeline.log")
    manifest = DocumentManifest()

    for strategy in ("fixed", "recursive", "semantic"):
        chunk_file = settings.chunks_dir / f"{strategy}_chunks.jsonl"
        if not chunk_file.exists():
            logger.warning("Missing %s — run scripts/chunk_corpus.py first.", chunk_file)
            continue

        chunks = _read_jsonl(chunk_file)
        t0 = time.perf_counter()
        store = FaissVectorStore(strategy)
        info = store.build_from_chunks(chunks)
        dt = (time.perf_counter() - t0) * 1000
        logger.info(
            "Built %-9s FAISS index | vectors=%4d | dim=%d | %.0f ms",
            strategy,
            info["num_vectors"],
            info["dimension"],
            dt,
        )

        # Quick retrieval smoke test
        hits = store.search(
            "What is the methane emission factor for diaphragm pneumatic pumps?",
            top_k=2,
        )
        for rank, h in enumerate(hits, start=1):
            logger.info(
                "   Top-%d [%.4f] %s | p.%d | %-5s | %s",
                rank,
                h["similarity_score"],
                h["filename"][:32],
                h["page_start"],
                h["content_type"],
                h["chunk_id"],
            )

    for rec in manifest.list_documents():
        manifest.update_status(rec["doc_id"], "indexed")


if __name__ == "__main__":
    main()