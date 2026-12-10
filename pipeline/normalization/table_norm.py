from __future__ import annotations

import re
from typing import Any, Dict, List


def _edges_align(edges_a: List[float], edges_b: List[float], tol: float = 14.0) -> bool:
    if not edges_a or not edges_b:
        return True
    if abs(len(edges_a) - len(edges_b)) > 2:
        return False
    matched = sum(1 for ea in edges_a if any(abs(ea - eb) <= tol for eb in edges_b))
    return (matched / max(len(edges_a), 1)) >= 0.6


def _row_signature(row: List[str]) -> str:
    return "|".join(re.sub(r"\s+", " ", c).strip().lower() for c in row)


def _stitch_multipage_tables(raw_tables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge tables that continue onto page+1 without a new caption."""
    if not raw_tables:
        return []

    stitched: List[Dict[str, Any]] = []
    for tbl in raw_tables:
        if not stitched:
            copy_t = dict(tbl)
            copy_t["pages"] = [tbl["page"]]
            copy_t["source_table_ids"] = [tbl["table_id"]]
            copy_t["raw_rows"] = [list(r) for r in tbl["raw_rows"]]
            copy_t["footnotes"] = list(tbl.get("footnotes", []))
            stitched.append(copy_t)
            continue

        prev = stitched[-1]
        prev_last_page = prev["pages"][-1]
        same_cols = prev["quality"]["num_cols"] == tbl["quality"]["num_cols"]
        consecutive_page = tbl["page"] == prev_last_page + 1
        no_new_caption = tbl.get("caption") is None
        aligned = _edges_align(prev.get("col_edges", []), tbl.get("col_edges", []))

        if consecutive_page and same_cols and no_new_caption and aligned:
            incoming_rows = [list(r) for r in tbl["raw_rows"]]

            # Drop repeated header rows on continuation page
            if incoming_rows and prev["raw_rows"]:
                if _row_signature(incoming_rows[0]) == _row_signature(prev["raw_rows"][0]):
                    incoming_rows = incoming_rows[1:]
                elif (
                    len(incoming_rows) >= 2
                    and len(prev["raw_rows"]) >= 2
                    and _row_signature(incoming_rows[0]) == _row_signature(prev["raw_rows"][0])
                ):
                    incoming_rows = incoming_rows[1:]

            # Drop empty continuation header row (e.g., Appendix A p.4)
            if incoming_rows and all(not c.strip() for c in incoming_rows[0]):
                incoming_rows = incoming_rows[1:]

            # Stitch mid-sentence split row across page break (e.g., TGD7 Table 7.1 p.3->4)
            if incoming_rows and prev["raw_rows"]:
                last_prev = prev["raw_rows"][-1]
                first_new = incoming_rows[0]
                if (
                    first_new[0]
                    and first_new[0][0].islower()
                    and all(not c.strip() for c in first_new[1:])
                ):
                    last_prev[0] = (last_prev[0] + " " + first_new[0]).strip()
                    incoming_rows = incoming_rows[1:]

            prev["raw_rows"].extend(incoming_rows)
            prev["pages"].append(tbl["page"])
            prev["source_table_ids"].append(tbl["table_id"])
            for fn in tbl.get("footnotes", []):
                if fn not in prev["footnotes"]:
                    prev["footnotes"].append(fn)
        else:
            copy_t = dict(tbl)
            copy_t["pages"] = [tbl["page"]]
            copy_t["source_table_ids"] = [tbl["table_id"]]
            copy_t["raw_rows"] = [list(r) for r in tbl["raw_rows"]]
            copy_t["footnotes"] = list(tbl.get("footnotes", []))
            stitched.append(copy_t)

    return stitched


def _detect_headers_and_body(rows: List[List[str]]) -> tuple[List[str], List[List[str]]]:
    """Flatten 2-level headers when row 0 has merged group labels above row 1 sub-headers."""
    if not rows:
        return [], []
    if len(rows) == 1:
        return [c.replace("\n", " ").strip() or f"col_{i+1}" for i, c in enumerate(rows[0])], []

    r0, r1 = rows[0], rows[1]
    # Heuristic for 2-level header: row 1 has blank first cell(s) and unit/sub-header labels in remaining cells
    r1_first_blank = not r1[0].strip()
    r1_has_subheaders = sum(1 for c in r1[1:] if c.strip()) >= 1
    r1_mostly_non_numeric = not any(
        re.fullmatch(r"[\d,.$%\-]+", c.strip()) for c in r1 if c.strip()
    )

    if len(rows) >= 3 and r1_first_blank and r1_has_subheaders and r1_mostly_non_numeric:
        # Forward-fill group header across row 0
        filled_r0 = []
        last_grp = ""
        for c in r0:
            val = c.replace("\n", " ").strip()
            if val:
                last_grp = val
            filled_r0.append(last_grp)

        headers = []
        for i, (h0, h1) in enumerate(zip(filled_r0, r1)):
            s1 = h1.replace("\n", " ").strip()
            if h0 and s1 and h0.lower() != s1.lower():
                headers.append(f"{h0} - {s1}")
            else:
                headers.append(h0 or s1 or f"col_{i+1}")
        return headers, rows[2:]

    headers = [c.replace("\n", " ").strip() or f"col_{i+1}" for i, c in enumerate(r0)]
    return headers, rows[1:]


def _to_markdown(headers: List[str], records: List[Dict[str, str]]) -> str:
    if not headers:
        return ""
    cols = list(records[0].keys()) if records else headers
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for rec in records:
        vals = [rec.get(c, "").replace("\n", " ").replace("|", "\\|") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def normalize_tables(raw_tables: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Normalize raw tables without modifying raw_rows:
      - stitch multi-page continuations
      - flatten 2-level headers
      - propagate sector-banner rows and vertically merged cells
      - preserve blank template tables explicitly
    """
    stitched = _stitch_multipage_tables(raw_tables)
    normalized_tables: List[Dict[str, Any]] = []
    stats = {
        "raw_count": len(raw_tables),
        "stitched_count": len(stitched),
        "sector_propagations": 0,
        "vertical_fills": 0,
        "template_tables": 0,
    }

    for tbl in stitched:
        rows = tbl["raw_rows"]
        headers, body = _detect_headers_and_body(rows)
        is_template = tbl["quality"]["status"] == "template_table"
        qa_flags: List[str] = []

        if is_template:
            stats["template_tables"] += 1
            normalized_tables.append(
                {
                    "table_id": tbl["table_id"],
                    "source_table_ids": tbl["source_table_ids"],
                    "doc_id": tbl["doc_id"],
                    "pages": tbl["pages"],
                    "caption": tbl.get("caption"),
                    "footnotes": tbl.get("footnotes", []),
                    "is_template": True,
                    "headers": headers,
                    "records": [],
                    "markdown": _to_markdown(headers, []),
                    "qa_flags": ["blank_template_table"],
                }
            )
            continue

        # Sector-banner rows only appear in >=3-column tables and are short category titles
        has_sectors = len(headers) >= 3 and any(
            r[0].strip() and len(r[0].strip()) <= 80 and all(not c.strip() for c in r[1:])
            for r in body
        )

        records: List[Dict[str, str]] = []
        current_sector = ""
        last_col_vals = [""] * len(headers)

        for r in body:
            cleaned = [c.replace("\n", " ").strip() for c in r]
            if all(not c for c in cleaned):
                continue

            # Sector-heading banner row (e.g., "Oil & Gas Production and Gathering & Boosting")
            if has_sectors and cleaned[0] and len(cleaned[0]) <= 80 and all(not c for c in cleaned[1:]):
                current_sector = cleaned[0]
                stats["sector_propagations"] += 1
                continue

            row_dict: Dict[str, str] = {}
            if has_sectors:
                row_dict["Sector / Group"] = current_sector

            for col_idx, col_name in enumerate(headers):
                val = cleaned[col_idx] if col_idx < len(cleaned) else ""
                # Forward-fill vertically merged cells (e.g., "Mitigated" or Service col)
                if not val and last_col_vals[col_idx]:
                    # Only forward-fill non-numeric categorical columns (status, service, component)
                    if not re.fullmatch(r"[\d,.$%\-–]+", last_col_vals[col_idx]):
                        val = last_col_vals[col_idx]
                        stats["vertical_fills"] += 1
                elif val:
                    last_col_vals[col_idx] = val
                row_dict[col_name] = val

            records.append(row_dict)

        if not tbl.get("caption"):
            qa_flags.append("missing_caption")
        if len(tbl["pages"]) > 1:
            qa_flags.append("stitched_multipage")

        normalized_tables.append(
            {
                "table_id": tbl["table_id"],
                "source_table_ids": tbl["source_table_ids"],
                "doc_id": tbl["doc_id"],
                "pages": tbl["pages"],
                "caption": tbl.get("caption"),
                "footnotes": tbl.get("footnotes", []),
                "is_template": False,
                "headers": headers,
                "records": records,
                "markdown": _to_markdown(headers, records),
                "qa_flags": qa_flags,
            }
        )

    return {"tables": normalized_tables, "stats": stats}