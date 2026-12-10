import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from pipeline.ingestion.manifest import DocumentManifest
from pipeline.normalization.figure_enrich import enrich_figures
from pipeline.normalization.table_norm import normalize_tables
from pipeline.normalization.text_norm import normalize_text_blocks
from pipeline.rag.gemini_client import GeminiKeyRotator
from pipeline.utils.logging_config import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize extracted OGMP documents.")
    parser.add_argument(
        "--skip-vlm",
        action="store_true",
        help="Run text & table normalization only (fast, 0 Gemini API calls).",
    )
    args = parser.parse_args()

    logger = setup_logging(settings.log_level, settings.reports_dir / "pipeline.log")
    manifest = DocumentManifest()
    docs = manifest.list_documents()
    gemini = None if args.skip_vlm else GeminiKeyRotator()

    if not args.skip_vlm and not gemini.has_valid_keys:
        logger.warning(
            "No real GEMINI_API_KEYS found in .env — running without VLM descriptions."
        )

    qa_report = []
    for rec in docs:
        doc_id = rec["doc_id"]
        raw_path = settings.extracted_dir / f"{doc_id}.json"
        if not raw_path.exists():
            logger.warning("Skipping %s (no extracted JSON found)", doc_id)
            continue

        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        norm_text = normalize_text_blocks(raw["text_blocks"])
        tbl_res = normalize_tables(raw["tables"])
        norm_figs = enrich_figures(raw["figures"], gemini=gemini, use_vlm=not args.skip_vlm)

        norm_payload = {
            "doc_id": doc_id,
            "filename": raw["filename"],
            "page_count": raw["page_count"],
            "text_blocks": norm_text,
            "footnotes": raw["footnotes"],
            "tables": tbl_res["tables"],
            "figures": norm_figs,
            "qa_stats": tbl_res["stats"],
        }

        out_path = settings.normalized_dir / f"{doc_id}.json"
        out_path.write_text(
            json.dumps(norm_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifest.update_status(doc_id, "normalized")

        t_stats = tbl_res["stats"]
        vlm_ok = sum(1 for f in norm_figs if f.get("enrichment_status") == "vlm_ok")
        logger.info(
            "%s | %-40s | txt=%3d | tbl %2d->%2d (sec=%d, fill=%2d, tmpl=%d) | figs=%2d (vlm=%2d)",
            doc_id,
            raw["filename"][:40],
            len(norm_text),
            t_stats["raw_count"],
            t_stats["stitched_count"],
            t_stats["sector_propagations"],
            t_stats["vertical_fills"],
            t_stats["template_tables"],
            len(norm_figs),
            vlm_ok,
        )
        qa_report.append(
            {
                "doc_id": doc_id,
                "filename": raw["filename"],
                "normalized_text_blocks": len(norm_text),
                "table_stats": t_stats,
                "figures_total": len(norm_figs),
                "figures_vlm_enriched": vlm_ok,
            }
        )

    report_path = settings.reports_dir / "normalization_qa_report.json"
    report_path.write_text(
        json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved QA report to %s", report_path)


if __name__ == "__main__":
    main()