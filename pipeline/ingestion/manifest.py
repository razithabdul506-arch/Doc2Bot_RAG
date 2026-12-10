from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import fitz  # PyMuPDF

from app.config import settings


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class DocumentManifest:
    """SQLite-backed document registry with SHA-256 deduplication and PDF profiling."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.manifest_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    sha256 TEXT UNIQUE NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    total_chars INTEGER NOT NULL,
                    pdf_type TEXT NOT NULL,
                    ocr_pages_json TEXT NOT NULL,
                    page_profiles_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    ingested_at TEXT NOT NULL
                )
                """
            )

    def get_by_sha256(self, sha256: str) -> Dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY filename ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def update_status(self, doc_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET status = ? WHERE doc_id = ?",
                (status, doc_id),
            )

    def ingest_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """Register a PDF idempotently and profile every page without hardcoding."""
        if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported or missing PDF file: {pdf_path}")

        sha256 = compute_sha256(pdf_path)
        existing = self.get_by_sha256(sha256)
        if existing:
            return {"action": "skipped_duplicate", "record": existing}

        doc_id = f"DOC_{sha256[:8].upper()}"
        page_profiles: List[Dict[str, Any]] = []
        ocr_pages: List[int] = []
        total_chars = 0

        with fitz.open(pdf_path) as doc:
            metadata = {k: str(v) for k, v in (doc.metadata or {}).items() if v}
            page_count = len(doc)

            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                char_count = len(text.strip())
                image_count = len(page.get_images(full=True))
                drawing_count = len(page.get_drawings())
                total_chars += char_count

                if char_count < settings.ocr_char_threshold and (
                    image_count > 0 or drawing_count > 0
                ):
                    page_type = "needs_ocr"
                    ocr_pages.append(idx)
                elif image_count > 1 or drawing_count > 25:
                    page_type = "mixed_visual"
                else:
                    page_type = "born_digital"

                page_profiles.append(
                    {
                        "page": idx,
                        "char_count": char_count,
                        "image_count": image_count,
                        "drawing_count": drawing_count,
                        "page_type": page_type,
                    }
                )

        if len(ocr_pages) == page_count:
            pdf_type = "scanned"
        elif len(ocr_pages) > 0:
            pdf_type = "hybrid"
        else:
            pdf_type = "born_digital"

        record = {
            "doc_id": doc_id,
            "filename": pdf_path.name,
            "file_path": str(pdf_path.resolve()),
            "sha256": sha256,
            "file_size_bytes": pdf_path.stat().st_size,
            "page_count": page_count,
            "total_chars": total_chars,
            "pdf_type": pdf_type,
            "ocr_pages_json": json.dumps(ocr_pages),
            "page_profiles_json": json.dumps(page_profiles),
            "metadata_json": json.dumps(metadata, ensure_ascii=False),
            "status": "ingested",
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, file_path, sha256, file_size_bytes,
                    page_count, total_chars, pdf_type, ocr_pages_json,
                    page_profiles_json, metadata_json, status, ingested_at
                ) VALUES (
                    :doc_id, :filename, :file_path, :sha256, :file_size_bytes,
                    :page_count, :total_chars, :pdf_type, :ocr_pages_json,
                    :page_profiles_json, :metadata_json, :status, :ingested_at
                )
                """,
                record,
            )

        return {"action": "ingested", "record": record}