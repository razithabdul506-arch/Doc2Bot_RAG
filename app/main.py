from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.pipeline_runner import process_single_pdf
from app.schemas.models import ChatRequest, ChatResponse, SearchRequest
from pipeline.ingestion.manifest import DocumentManifest, compute_sha256
from pipeline.rag.engine import RAGEngine
from pipeline.utils.logging_config import setup_logging

logger = setup_logging(settings.log_level, settings.reports_dir / "api.log")

app = FastAPI(
    title="OGMP Intelligent Document-to-Chatbot Pipeline",
    description="Multimodal PDF extraction, chunking comparison, visualization, FAISS retrieval & grounded RAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

manifest = DocumentManifest()
rag_engine = RAGEngine()

figures_root = settings.extracted_dir / "figures"
figures_root.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=str(figures_root)), name="figures")

frontend_dir = settings.project_root / "frontend"
if (frontend_dir / "css").exists():
    app.mount("/css", StaticFiles(directory=str(frontend_dir / "css")), name="css")
if (frontend_dir / "js").exists():
    app.mount("/js", StaticFiles(directory=str(frontend_dir / "js")), name="js")


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_file = frontend_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "API is running. Open /docs for Swagger UI or add frontend/index.html."}


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    docs = manifest.list_documents()
    return {
        "status": "ok",
        "documents_count": len(docs),
        "embedding_model": settings.embedding_model,
        "gemini_model": settings.gemini_model,
        "gemini_keys_configured": len(rag_engine.gemini.api_keys),
    }


@app.get("/api/documents")
def list_documents() -> List[Dict[str, Any]]:
    docs = manifest.list_documents()
    enriched = []
    for d in docs:
        norm_path = settings.normalized_dir / f"{d['doc_id']}.json"
        tbl_count = fig_count = txt_count = 0
        if norm_path.exists():
            data = json.loads(norm_path.read_text(encoding="utf-8"))
            txt_count = len(data.get("text_blocks", []))
            tbl_count = len(data.get("tables", []))
            fig_count = len(data.get("figures", []))
        enriched.append(
            {
                "doc_id": d["doc_id"],
                "filename": d["filename"],
                "page_count": d["page_count"],
                "total_chars": d["total_chars"],
                "pdf_type": d["pdf_type"],
                "status": d["status"],
                "text_blocks": txt_count,
                "tables_count": tbl_count,
                "figures_count": fig_count,
                "ingested_at": d["ingested_at"],
            }
        )
    return enriched


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = Path(file.filename).name
    tmp_dest = settings.raw_dir / f"_tmp_{safe_name}"
    with tmp_dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    sha = compute_sha256(tmp_dest)
    existing = manifest.get_by_sha256(sha)
    if existing and existing["status"] == "indexed":
        tmp_dest.unlink(missing_ok=True)
        return {
            "action": "skipped_duplicate",
            "doc_id": existing["doc_id"],
            "filename": existing["filename"],
        }

    dest = settings.raw_dir / safe_name
    if dest.exists():
        dest = settings.raw_dir / f"{sha[:6]}_{safe_name}"
    tmp_dest.replace(dest)

    try:
        result = process_single_pdf(dest, use_vlm=False)
        for strat in ("fixed", "recursive", "semantic"):
            rag_engine.reload_strategy(strat)
        return result
    except Exception as exc:
        logger.exception("Failed processing uploaded PDF %s", safe_name)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/documents/{doc_id}/content")
def get_document_content(doc_id: str) -> Dict[str, Any]:
    norm_path = settings.normalized_dir / f"{doc_id}.json"
    if not norm_path.exists():
        raise HTTPException(status_code=404, detail=f"Normalized data not found for {doc_id}")
    data = json.loads(norm_path.read_text(encoding="utf-8"))
    for fig in data.get("figures", []):
        img_name = Path(fig["image_path"]).name
        fig["image_url"] = f"/figures/{doc_id}/{img_name}"
    return data


@app.get("/api/chunks")
def get_chunks(
    strategy: str = Query(default="recursive", pattern="^(fixed|recursive|semantic)$"),
    doc_id: Optional[str] = None,
    content_type: Optional[str] = Query(default=None, pattern="^(text|table|image)$"),
    limit: int = Query(default=200, ge=1, le=1000),
) -> Dict[str, Any]:
    path = settings.chunks_dir / f"{strategy}_chunks.jsonl"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Chunks file not found for strategy '{strategy}'")

    chunks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if doc_id and item.get("doc_id") != doc_id:
            continue
        if content_type and item.get("content_type") != content_type:
            continue
        if item.get("image_path"):
            item["image_url"] = f"/figures/{item['doc_id']}/{Path(item['image_path']).name}"
        chunks.append(item)
        if len(chunks) >= limit:
            break

    return {"strategy": strategy, "count": len(chunks), "chunks": chunks}


@app.get("/api/viz/analytics")
def get_viz_analytics() -> Dict[str, Any]:
    path = settings.reports_dir / "chunking_analytics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chunking analytics not found. Run chunk_corpus.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/search")
def semantic_search(req: SearchRequest) -> Dict[str, Any]:
    try:
        hits = rag_engine.retrieve(
            query=req.query,
            strategy=req.strategy,
            top_k=req.top_k,
            doc_id=req.doc_id,
            content_type=req.content_type,
        )
        for h in hits:
            if h.get("image_path"):
                h["image_url"] = f"/figures/{h['doc_id']}/{Path(h['image_path']).name}"
        return {"query": req.query, "strategy": req.strategy, "results": hits}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/chat", response_model=ChatResponse)
def rag_chat(req: ChatRequest) -> Dict[str, Any]:
    try:
        res = rag_engine.answer(
            question=req.question,
            strategy=req.strategy,
            top_k=req.top_k,
            doc_id=req.doc_id,
            content_type=req.content_type,
        )
        for s in res.get("sources", []):
            if s.get("image_path"):
                s["image_url"] = f"/figures/{s['doc_id']}/{Path(s['image_path']).name}"
        return res
    except Exception as exc:
        logger.exception("RAG chat error")
        raise HTTPException(status_code=500, detail=str(exc))