import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from pipeline.extraction.figures import extract_figures_from_pdf
from pipeline.extraction.tables import extract_tables_from_pdf
from pipeline.extraction.text import extract_text_from_pdf
from pipeline.ingestion.manifest import DocumentManifest
from pipeline.utils.logging_config import setup_logging


def main() -> None:
    logger = setup_logging(settings.log_level, settings.reports_dir / "pipeline.log")
    manifest = DocumentManifest()
    docs = manifest.list_documents()

    if not docs:
        logger.warning("No ingested documents found. Run scripts/ingest_corpus.py first.")
        return

    summary = []
    for rec in docs:
        doc_id = rec["doc_id"]
        pdf_path = Path(rec["file_path"])
        ocr_pages = json.loads(rec["ocr_pages_json"])

        table_res = extract_tables_from_pdf(pdf_path, doc_id)
        tables = table_res["tables"]
        page_table_bboxes = table_res["page_table_bboxes"]

        figures = extract_figures_from_pdf(pdf_path, doc_id, page_table_bboxes)
        page_fig_bboxes: dict[int, list[list[float]]] = {}
        for fig in figures:
            page_fig_bboxes.setdefault(fig["page"], []).append(fig["bbox"])

        text_res = extract_text_from_pdf(
            pdf_path, doc_id, page_table_bboxes, ocr_pages, page_figure_bboxes=page_fig_bboxes
        )

        raw_payload = {
            "doc_id": doc_id,
            "filename": rec["filename"],
            "page_count": rec["page_count"],
            "body_font_size": text_res["body_font_size"],
            "text_blocks": text_res["text_blocks"],
            "footnotes": text_res["footnotes"],
            "tables": tables,
            "figures": figures,
        }

        out_json = settings.extracted_dir / f"{doc_id}.json"
        out_json.write_text(
            json.dumps(raw_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifest.update_status(doc_id, "extracted")

        accepted = sum(1 for t in tables if t["quality"]["status"] == "accepted")
        templates = sum(1 for t in tables if t["quality"]["status"] == "template_table")
        review = sum(1 for t in tables if t["quality"]["status"] == "needs_review")

        logger.info(
            "%s | %-44s | txt=%3d | tbl=%2d (ok=%2d, tmpl=%d, rev=%d) | figs=%2d",
            doc_id,
            rec["filename"][:44],
            len(text_res["text_blocks"]),
            len(tables),
            accepted,
            templates,
            review,
            len(figures),
        )
        summary.append(
            {
                "doc_id": doc_id,
                "filename": rec["filename"],
                "text_blocks": len(text_res["text_blocks"]),
                "footnotes": len(text_res["footnotes"]),
                "tables_total": len(tables),
                "tables_accepted": accepted,
                "tables_template": templates,
                "tables_review": review,
                "figures_extracted": len(figures),
            }
        )

    report_path = settings.reports_dir / "extraction_summary.json"
    report_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved extraction summary to %s", report_path)


if __name__ == "__main__":
    main()