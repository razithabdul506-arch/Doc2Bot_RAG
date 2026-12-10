from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
WORD_TOKEN_RE = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    # Approximate token count (~1.3 tokens per word) when offline
    return max(1, int(len(WORD_TOKEN_RE.findall(text)) * 1.3))


def split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def chunk_fixed(
    doc_data: Dict[str, Any],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> List[Dict[str, Any]]:
    """Fixed-size token window chunking (uses tiktoken if online, word-window fallback if offline)."""
    doc_id = doc_data["doc_id"]
    filename = doc_data["filename"]
    blocks = doc_data.get("text_blocks", [])

    units: List[Any] = []
    unit_meta: List[tuple[int, str]] = []
    for blk in blocks:
        txt = blk["text"].strip()
        if not txt:
            continue
        if _ENC is not None:
            toks = _ENC.encode(txt + "\n\n")
        else:
            toks = WORD_TOKEN_RE.findall(txt)
        units.extend(toks)
        unit_meta.extend([(blk["page_start"], blk["section"])] * len(toks))

    # Adjust window if using word fallback (~230 words ≈ 300 tokens)
    win = chunk_size if _ENC is not None else max(50, int(chunk_size / 1.3))
    ovl = chunk_overlap if _ENC is not None else max(10, int(chunk_overlap / 1.3))
    step = max(1, win - ovl)

    chunks: List[Dict[str, Any]] = []
    seq = 0
    for start in range(0, len(units), step):
        end = min(len(units), start + win)
        window = units[start:end]
        if not window:
            break
        text = (_ENC.decode(window) if _ENC is not None else " ".join(window)).strip()
        if not text:
            continue

        pages = [m[0] for m in unit_meta[start:end]]
        section = unit_meta[start][1]
        seq += 1
        actual_overlap = chunk_overlap if start > 0 else 0

        chunks.append(
            {
                "chunk_id": f"{doc_id}_FIXED_{seq:04d}",
                "doc_id": doc_id,
                "filename": filename,
                "strategy": "fixed",
                "content_type": "text",
                "page_start": min(pages),
                "page_end": max(pages),
                "section": section,
                "token_count": count_tokens(text),
                "char_count": len(text),
                "overlap_tokens": actual_overlap,
                "text": text,
                "table_id": None,
                "image_id": None,
                "image_path": None,
            }
        )
        if end >= len(units):
            break

    return chunks


def chunk_recursive(
    doc_data: Dict[str, Any],
    max_tokens: int = 300,
    overlap_sentences: int = 1,
) -> List[Dict[str, Any]]:
    """Hierarchical chunking: Section -> Paragraph -> Sentence -> Words."""
    doc_id = doc_data["doc_id"]
    filename = doc_data["filename"]
    blocks = doc_data.get("text_blocks", [])

    # Group paragraphs by contiguous section
    sections: List[Dict[str, Any]] = []
    for blk in blocks:
        sec = blk["section"]
        if not sections or sections[-1]["section"] != sec:
            sections.append({"section": sec, "blocks": [blk]})
        else:
            sections[-1]["blocks"].append(blk)

    chunks: List[Dict[str, Any]] = []
    seq = 0

    for sec_group in sections:
        sec_name = sec_group["section"]
        # Flatten section into (sentence, page) units
        units: List[tuple[str, int]] = []
        for blk in sec_group["blocks"]:
            for sent in split_sentences(blk["text"]):
                if count_tokens(sent) <= max_tokens:
                    units.append((sent, blk["page_start"]))
                else:
                    # Fallback to word-level split only if a single sentence exceeds max_tokens
                    words = sent.split()
                    buf: List[str] = []
                    for w in words:
                        if count_tokens(" ".join(buf + [w])) > max_tokens and buf:
                            units.append((" ".join(buf), blk["page_start"]))
                            buf = [w]
                        else:
                            buf.append(w)
                    if buf:
                        units.append((" ".join(buf), blk["page_start"]))

        idx = 0
        while idx < len(units):
            cur_sents: List[str] = []
            cur_pages: List[int] = []
            cur_toks = 0
            start_idx = idx

            while idx < len(units):
                s_txt, s_pg = units[idx]
                s_tok = count_tokens(s_txt)
                if cur_sents and cur_toks + s_tok > max_tokens:
                    break
                cur_sents.append(s_txt)
                cur_pages.append(s_pg)
                cur_toks += s_tok
                idx += 1

            chunk_text = f"[{sec_name}]\n" + " ".join(cur_sents)
            seq += 1
            overlap_toks = (
                count_tokens(" ".join(u[0] for u in units[start_idx : start_idx + overlap_sentences]))
                if start_idx > 0 and overlap_sentences > 0
                else 0
            )
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_REC_{seq:04d}",
                    "doc_id": doc_id,
                    "filename": filename,
                    "strategy": "recursive",
                    "content_type": "text",
                    "page_start": min(cur_pages),
                    "page_end": max(cur_pages),
                    "section": sec_name,
                    "token_count": count_tokens(chunk_text),
                    "char_count": len(chunk_text),
                    "overlap_tokens": overlap_toks,
                    "text": chunk_text,
                    "table_id": None,
                    "image_id": None,
                    "image_path": None,
                }
            )

            if idx < len(units) and overlap_sentences > 0:
                idx = max(start_idx + 1, idx - overlap_sentences)

    return chunks


def chunk_semantic(
    doc_data: Dict[str, Any],
    embedder,
    breakpoint_percentile: float = 25.0,
    min_tokens: int = 80,
    max_tokens: int = 400,
) -> List[Dict[str, Any]]:
    """
    Embedding-based semantic chunking: computes cosine similarity between
    consecutive sentences and splits at semantic topic shifts.
    """
    doc_id = doc_data["doc_id"]
    filename = doc_data["filename"]
    blocks = doc_data.get("text_blocks", [])

    sentences: List[Dict[str, Any]] = []
    for blk in blocks:
        for sent in split_sentences(blk["text"]):
            sentences.append(
                {
                    "text": sent,
                    "page": blk["page_start"],
                    "section": blk["section"],
                    "tokens": count_tokens(sent),
                }
            )

    if not sentences:
        return []

    if len(sentences) == 1:
        s = sentences[0]
        return [
            {
                "chunk_id": f"{doc_id}_SEM_0001",
                "doc_id": doc_id,
                "filename": filename,
                "strategy": "semantic",
                "content_type": "text",
                "page_start": s["page"],
                "page_end": s["page"],
                "section": s["section"],
                "token_count": s["tokens"],
                "char_count": len(s["text"]),
                "overlap_tokens": 0,
                "text": s["text"],
                "table_id": None,
                "image_id": None,
                "image_path": None,
            }
        ]

    vecs = embedder.encode(
        [s["text"] for s in sentences],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    sims = np.sum(vecs[:-1] * vecs[1:], axis=1)
    threshold = float(np.percentile(sims, breakpoint_percentile))

    chunks: List[Dict[str, Any]] = []
    cur_group = [sentences[0]]
    cur_tokens = sentences[0]["tokens"]
    seq = 0

    def _flush(group: List[Dict[str, Any]]) -> None:
        nonlocal seq
        seq += 1
        sec = group[0]["section"]
        body = " ".join(g["text"] for g in group)
        full_text = f"[{sec}]\n{body}"
        pages = [g["page"] for g in group]
        chunks.append(
            {
                "chunk_id": f"{doc_id}_SEM_{seq:04d}",
                "doc_id": doc_id,
                "filename": filename,
                "strategy": "semantic",
                "content_type": "text",
                "page_start": min(pages),
                "page_end": max(pages),
                "section": sec,
                "token_count": count_tokens(full_text),
                "char_count": len(full_text),
                "overlap_tokens": 0,
                "text": full_text,
                "table_id": None,
                "image_id": None,
                "image_path": None,
            }
        )

    for i in range(1, len(sentences)):
        sent = sentences[i]
        sim = float(sims[i - 1])
        is_semantic_break = sim < threshold and cur_tokens >= min_tokens
        exceeds_max = cur_tokens + sent["tokens"] > max_tokens

        if is_semantic_break or exceeds_max:
            _flush(cur_group)
            cur_group = [sent]
            cur_tokens = sent["tokens"]
        else:
            cur_group.append(sent)
            cur_tokens += sent["tokens"]

    if cur_group:
        _flush(cur_group)

    return chunks