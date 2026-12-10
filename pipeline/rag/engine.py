from __future__ import annotations

import time
from typing import Any, Dict, List

from pipeline.indexing.faiss_store import FaissVectorStore
from pipeline.rag.gemini_client import GeminiKeyRotator


ABSTENTION_TEXT = (
    "The uploaded documents do not contain enough information to answer this question."
)

SYSTEM_PROMPT = (
    "You are a technical Oil & Gas Methane Partnership (OGMP) document assistant.\n"
    "Rules:\n"
    "1. Answer ONLY using the provided context blocks. Never invent numbers, units, or facts.\n"
    "2. Format your response cleanly using concise bullet points (avoid long paragraph walls).\n"
    "3. Wrap key values, numbers, equipment names, and core answers in **bold** so they stand out visually.\n"
    "4. Cite every key claim inline using [Filename, p. X] (or [Filename, pp. X-Y]). Keep citations concise inside brackets.\n"
    "5. Preserve exact numerical values and units (e.g., scfh, scmh, scm/hour/pump, psig).\n"
    f"6. If the provided context does not contain enough information to answer the question, "
    f"reply with ONLY this exact sentence: '{ABSTENTION_TEXT}'"
)


class RAGEngine:
    """Retrieves multimodal chunks from FAISS and generates grounded Gemini answers."""

    def __init__(self, min_score: float = 0.45) -> None:
        self.stores: Dict[str, FaissVectorStore] = {}
        self.gemini = GeminiKeyRotator()
        self.min_score = min_score

    def _get_store(self, strategy: str) -> FaissVectorStore:
        strategy = strategy.lower()
        if strategy not in ("fixed", "recursive", "semantic"):
            raise ValueError(f"Unsupported chunking strategy: {strategy}")
        if strategy not in self.stores:
            store = FaissVectorStore(strategy)
            store.load()
            self.stores[strategy] = store
        return self.stores[strategy]

    def reload_strategy(self, strategy: str) -> None:
        if strategy in self.stores:
            del self.stores[strategy]

    def retrieve(
        self,
        query: str,
        strategy: str = "recursive",
        top_k: int = 6,
        doc_id: str | None = None,
        content_type: str | None = None,
    ) -> List[Dict[str, Any]]:
        store = self._get_store(strategy)
        return store.search(
            query=query, top_k=top_k, doc_id=doc_id, content_type=content_type
        )

    @staticmethod
    def _format_page_label(s: Dict[str, Any]) -> str:
        if s["page_start"] == s["page_end"]:
            return f"p. {s['page_start']}"
        return f"pp. {s['page_start']}-{s['page_end']}"

    def _extractive_fallback(self, sources: List[Dict[str, Any]]) -> str:
        bullets = []
        for s in sources[:3]:
            page_label = self._format_page_label(s)
            snippet = " ".join(s["text"].split())
            if len(snippet) > 280:
                snippet = snippet[:277].rstrip() + "..."
            bullets.append(f"- {snippet} [{s['filename']}, {page_label}]")
        return "\n".join(bullets)

    def answer(
        self,
        question: str,
        strategy: str = "recursive",
        top_k: int = 6,
        doc_id: str | None = None,
        content_type: str | None = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        raw_sources = self.retrieve(
            query=question,
            strategy=strategy,
            top_k=top_k,
            doc_id=doc_id,
            content_type=content_type,
        )

        sources = [
            s for s in raw_sources if s.get("similarity_score", 0.0) >= self.min_score
        ]

        if not sources:
            return {
                "question": question,
                "strategy": strategy,
                "answer": ABSTENTION_TEXT,
                "sources": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        context_blocks = []
        for idx, s in enumerate(sources, start=1):
            page_label = self._format_page_label(s)
            extra = ""
            if s.get("table_id"):
                extra = f" | TableID: {s['table_id']}"
            elif s.get("image_id"):
                extra = f" | ImageID: {s['image_id']}"
            header = (
                f"[Source {idx} | {s['filename']} | {page_label} | "
                f"Type: {s['content_type']}{extra} | Score: {s['similarity_score']}]"
            )
            context_blocks.append(f"{header}\n{s['text']}")

        prompt = (
            "Context:\n\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nQuestion: {question}\n\nGrounded Answer (concise bullets, **bold** key values, inline citations):"
        )

        try:
            answer_text = self.gemini.generate_text(
                prompt=prompt, system_instruction=SYSTEM_PROMPT, temperature=0.1
            ).strip()
        except Exception:
            answer_text = self._extractive_fallback(sources)

        if ABSTENTION_TEXT.lower() in answer_text.lower():
            answer_text = ABSTENTION_TEXT
            sources = []

        return {
            "question": question,
            "strategy": strategy,
            "answer": answer_text,
            "sources": sources,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }