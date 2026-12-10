from __future__ import annotations

import statistics
from typing import Any, Dict, List


def summarize_chunk_list(chunks: List[Dict[str, Any]], runtime_ms: float) -> Dict[str, Any]:
    if not chunks:
        return {
            "count": 0,
            "avg_tokens": 0.0,
            "median_tokens": 0.0,
            "min_tokens": 0,
            "max_tokens": 0,
            "std_tokens": 0.0,
            "avg_overlap_tokens": 0.0,
            "runtime_ms": round(runtime_ms, 2),
            "token_lengths": [],
        }

    lengths = [c["token_count"] for c in chunks]
    overlaps = [c.get("overlap_tokens", 0) for c in chunks]
    return {
        "count": len(chunks),
        "avg_tokens": round(sum(lengths) / len(lengths), 2),
        "median_tokens": round(float(statistics.median(lengths)), 2),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "std_tokens": round(float(statistics.stdev(lengths)), 2) if len(lengths) > 1 else 0.0,
        "avg_overlap_tokens": round(sum(overlaps) / len(overlaps), 2),
        "runtime_ms": round(runtime_ms, 2),
        "token_lengths": lengths,
    }