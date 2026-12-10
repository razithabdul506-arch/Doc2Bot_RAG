from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

import pymupdf

from app.config import settings


FIG_CAPTION_RE = re.compile(
    r"^\s*(Figure|Fig\.|Exhibit)\s+[A-Za-z0-9.\-]+.*", re.IGNORECASE
)


def _overlaps(a: List[float], b: List[float], pad: float = 0.0) -> bool:
    return not (
        a[2] + pad < b[0]
        or a[0] - pad > b[2]
        or a[3] + pad < b[1]
        or a[1] - pad > b[3]
    )


def _union(a: List[float], b: List[float]) -> List[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _cluster_boxes(boxes: List[List[float]], pad: float = 18.0) -> List[List[float]]:
    """Iteratively merge nearby/overlapping visual primitives into figure regions."""
    clusters = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        merged: List[List[float]] = []
        used = [False] * len(clusters)
        for i in range(len(clusters)):
            if used[i]:
                continue
            cur = clusters[i]
            used[i] = True
            for j in range(i + 1, len(clusters)):
                if not used[j] and _overlaps(cur, clusters[j], pad=pad):
                    cur = _union(cur, clusters[j])
                    used[j] = True
                    changed = True
            merged.append(cur)
        clusters = merged
    return clusters


def _find_repeating_image_hashes(doc: pymupdf.Document) -> Set[str]:
    """Identify decorative logos/stamps that repeat across >40% of pages."""
    if len(doc) < 3:
        return set()
    hash_pages: Counter[str] = Counter()
    for page in doc:
        seen: Set[str] = set()
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            try:
                base = doc.extract_image(xref)
                h = hashlib.sha256(base["image"]).hexdigest()[:16]
                seen.add(h)
            except Exception:
                continue
        for h in seen:
            hash_pages[h] += 1
    cutoff = max(2, int(len(doc) * 0.4))
    return {h for h, cnt in hash_pages.items() if cnt >= cutoff}


def _find_nearest_caption(
    page_captions: List[Dict[str, Any]],
    region: List[float],
    prev_page_trailing_caption: str | None,
) -> str | None:
    best_caption = None
    best_dist = 9999.0
    for cap in page_captions:
        cb = cap["bbox"]
        # Caption directly above or directly below the figure
        if cb[3] <= region[1] + 15:
            dist = region[1] - cb[3]
        elif cb[1] >= region[3] - 15:
            dist = cb[1] - region[3]
        else:
            continue
        if dist < best_dist and dist <= 120:
            best_dist = dist
            best_caption = cap["text"]
    if best_caption:
        return best_caption
    return prev_page_trailing_caption


def extract_figures_from_pdf(
    pdf_path: Path,
    doc_id: str,
    page_table_bboxes: Dict[int, List[List[float]]],
) -> List[Dict[str, Any]]:
    """
    Extract composite figures (raster images + vector diagrams) while filtering
    repeating logos and table borders. Renders each region at 200 DPI PNG.
    """
    figures_dir = settings.extracted_dir / "figures" / doc_id
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures: List[Dict[str, Any]] = []
    fig_seq = 0
    prev_trailing_caption: str | None = None

    with pymupdf.open(pdf_path) as doc:
        logo_hashes = _find_repeating_image_hashes(doc)

        for page_idx, page in enumerate(doc, start=1):
            pw, ph = page.rect.width, page.rect.height
            header_y = ph * 0.12
            footer_y = ph * 0.86
            t_bboxes = page_table_bboxes.get(page_idx, [])

            # 1. Collect candidate Figure/Exhibit captions on this page
            page_captions: List[Dict[str, Any]] = []
            for blk in page.get_text("dict").get("blocks", []):
                if blk.get("type") != 0:
                    continue
                txt = " ".join(
                    sp["text"]
                    for ln in blk.get("lines", [])
                    for sp in ln.get("spans", [])
                ).strip()
                txt = re.sub(r"\s+", " ", txt)
                if FIG_CAPTION_RE.match(txt):
                    page_captions.append({"text": txt, "bbox": list(blk["bbox"])})

            # 2. Collect non-decorative raster image bounding boxes
            primitives: List[List[float]] = []
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    base = doc.extract_image(xref)
                    h = hashlib.sha256(base["image"]).hexdigest()[:16]
                    if h in logo_hashes:
                        continue
                except Exception:
                    continue
                for rect in page.get_image_rects(xref):
                    b = [rect.x0, rect.y0, rect.x1, rect.y1]
                    if b[3] <= header_y or b[1] >= footer_y:
                        continue
                    if (b[2] - b[0]) < 25 or (b[3] - b[1]) < 20:
                        continue
                    if any(_overlaps(b, tb, pad=2.0) for tb in t_bboxes):
                        continue
                    primitives.append(b)

            # 3. Collect non-table vector drawing boxes (captures P&ID schematics)
            raw_drawings: List[List[float]] = []
            for d in page.get_drawings():
                r = d.get("rect")
                if not r:
                    continue
                b = [r.x0, r.y0, r.x1, r.y1]
                if b[3] <= header_y or b[1] >= footer_y:
                    continue
                # Skip thin footnote rules / underline strokes
                if (b[3] - b[1]) < 3 and (b[2] - b[0]) < pw * 0.5:
                    continue
                if any(_overlaps(b, tb, pad=4.0) for tb in t_bboxes):
                    continue
                raw_drawings.append(b)

            if len(raw_drawings) >= 8:
                for dc in _cluster_boxes(raw_drawings, pad=14.0):
                    if (dc[2] - dc[0]) >= 90 and (dc[3] - dc[1]) >= 60:
                        primitives.append(dc)

            # 4. Merge overlapping images + vector clusters into composite figures
            regions = _cluster_boxes(primitives, pad=18.0)
            regions = sorted(regions, key=lambda r: (round(r[1], 1), round(r[0], 1)))

            for reg in regions:
                w, h_box = reg[2] - reg[0], reg[3] - reg[1]
                if w < 50 or h_box < 40:
                    continue

                fig_seq += 1
                image_id = f"{doc_id}_P{page_idx:03d}_FIG{fig_seq:03d}"
                out_png = figures_dir / f"{image_id}.png"

                # Pad slightly for diagram labels around borders
                clip = pymupdf.Rect(
                    max(0, reg[0] - 8),
                    max(header_y, reg[1] - 8),
                    min(pw, reg[2] + 8),
                    min(footer_y, reg[3] + 8),
                )
                pix = page.get_pixmap(clip=clip, dpi=200)
                pix.save(str(out_png))

                caption = _find_nearest_caption(
                    page_captions, reg, prev_trailing_caption
                )
                figures.append(
                    {
                        "image_id": image_id,
                        "doc_id": doc_id,
                        "page": page_idx,
                        "image_path": str(out_png.relative_to(settings.project_root)),
                        "bbox": [round(float(v), 2) for v in clip],
                        "width_px": pix.width,
                        "height_px": pix.height,
                        "caption": caption,
                        "ocr_text": None,
                        "description": None,
                    }
                )

            # Track orphan captions (e.g., heading at bottom of page N, diagram on page N+1)
            used_caps = {f["caption"] for f in figures if f["page"] == page_idx}
            unused_caps = [c["text"] for c in page_captions if c["text"] not in used_caps]
            prev_trailing_caption = unused_caps[-1] if unused_caps else None

    return figures