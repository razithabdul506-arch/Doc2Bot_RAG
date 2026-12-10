import json
import sys
from pathlib import Path

# Allow running directly via: python scripts/ingest_corpus.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from pipeline.ingestion.manifest import DocumentManifest
from pipeline.utils.logging_config import setup_logging


def main() -> None:
    logger = setup_logging(settings.log_level, settings.reports_dir / "pipeline.log")
    manifest = DocumentManifest()

    pdf_files = sorted(settings.raw_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", settings.raw_dir)
        return

    summary = []
    for pdf_path in pdf_files:
        result = manifest.ingest_pdf(pdf_path)
        rec = result["record"]
        ocr_pages = json.loads(rec["ocr_pages_json"])
        logger.info(
            "%-17s | %s | %-46s | %2d pages | %6d chars | %-12s | OCR pages: %s",
            result["action"],
            rec["doc_id"],
            rec["filename"][:46],
            rec["page_count"],
            rec["total_chars"],
            rec["pdf_type"],
            ocr_pages,
        )
        summary.append(
            {
                "action": result["action"],
                "doc_id": rec["doc_id"],
                "filename": rec["filename"],
                "page_count": rec["page_count"],
                "total_chars": rec["total_chars"],
                "pdf_type": rec["pdf_type"],
                "ocr_pages": ocr_pages,
                "status": rec["status"],
            }
        )

    out_path = settings.reports_dir / "ingestion_summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved ingestion report to %s", out_path)
    logger.info("Configured Gemini API keys: %d", len(settings.gemini_api_keys))


if __name__ == "__main__":
    main()