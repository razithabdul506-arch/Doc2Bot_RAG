from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Natural-language search query")
    strategy: Literal["fixed", "recursive", "semantic"] = "recursive"
    top_k: int = Field(default=6, ge=1, le=20)
    doc_id: Optional[str] = None
    content_type: Optional[Literal["text", "table", "image"]] = None


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Question to ask the RAG chatbot")
    strategy: Literal["fixed", "recursive", "semantic"] = "recursive"
    top_k: int = Field(default=6, ge=1, le=15)
    doc_id: Optional[str] = None
    content_type: Optional[Literal["text", "table", "image"]] = None


class ChatResponse(BaseModel):
    question: str
    strategy: str
    answer: str
    sources: List[Dict[str, Any]]
    latency_ms: float