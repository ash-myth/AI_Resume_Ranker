from __future__ import annotations

import io
from collections import Counter

from resumeiq.ingestion.cleaner import sanitize_text
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import DocumentLayout, LayoutLine, TextSpan

logger = get_logger(__name__)


def _merge_adjacent_spans_on_rows(spans: list[TextSpan]) -> list[TextSpan]:
    """Merge horizontal word fragments on the same row separated by normal word spacing."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: ((s.y0 + s.y1) / 2.0, s.x0))
    heights = [max(4.0, s.y1 - s.y0) for s in ordered]
    y_tol = max(3.0, sorted(heights)[len(heights) // 2] * 0.45)

    rows: list[list[TextSpan]] = []
    for sp in ordered:
        ymid = (sp.y0 + sp.y1) / 2.0
        placed = False
        for row in reversed(rows[-5:]):
            row_ymid = sum((c.y0 + c.y1) / 2.0 for c in row) / len(row)
            if abs(ymid - row_ymid) <= y_tol:
                row.append(sp)
                placed = True
                break
        if not placed:
            rows.append([sp])

    merged_fragments: list[TextSpan] = []
    for row in rows:
        row.sort(key=lambda s: s.x0)
        cur = row[0].model_copy()
        for nxt in row[1:]:
            gap = nxt.x0 - cur.x1
            # Tight word-gap cap so narrow 2-column gutters (e.g. 5-10pt) never merge before column splitting
            word_gap_limit = max(5.0, max(cur.font_size, nxt.font_size) * 0.60)
            if gap <= word_gap_limit:
                sep = " " if gap > max(1.2, cur.font_size * 0.14) else ""
                cur.text = f"{cur.text}{sep}{nxt.text}"
                cur.x1 = max(cur.x1, nxt.x1)
                cur.y0 = min(cur.y0, nxt.y0)
                cur.y1 = max(cur.y1, nxt.y1)
                cur.font_size = max(cur.font_size, nxt.font_size)
                cur.is_bold = cur.is_bold or nxt.is_bold
            else:
                merged_fragments.append(cur)
                cur = nxt.model_copy()
        merged_fragments.append(cur)
    return merged_fragments


def _detect_column_split(fragments: list[TextSpan], page_width: float) -> float | None:
    """Detect a genuine vertical gutter separating two columns."""
    if len(fragments) < 12 or page_width <= 0:
        return None

    left_bound = int(page_width * 0.25)
    right_bound = int(page_width * 0.65)
    if right_bound <= left_bound:
        return None

    # Allow full-width top banners (y0 < 110) without breaking column detection below them
    body_frags = [f for f in fragments if f.y0 >= 110 or (f.x1 - f.x0) < page_width * 0.62]
    if len(body_frags) < 10:
        return None

    best_x: int | None = None
    min_crossings = len(body_frags)
    gutter_half_width = 2.0

    for x in range(left_bound, right_bound, 2):
        crossings = sum(1 for f in body_frags if f.x0 < (x + gutter_half_width) and f.x1 > (x - gutter_half_width))
        if crossings < min_crossings:
            min_crossings = crossings
            best_x = x

    if best_x is None or min_crossings > max(1, int(0.05 * len(body_frags))):
        return None

    left_frags = [f for f in body_frags if f.x1 <= best_x]
    right_frags = [f for f in body_frags if f.x0 >= best_x]
    if len(left_frags) >= 5 and len(right_frags) >= 5 and sum(len(f.text.strip()) for f in right_frags) >= 60:
        return float(best_x)
    return None


def _fragments_to_lines(fragments: list[TextSpan], column_idx: int) -> list[LayoutLine]:
    if not fragments:
        return []
    ordered = sorted(fragments, key=lambda s: ((s.y0 + s.y1) / 2.0, s.x0))
    heights = [max(4.0, s.y1 - s.y0) for s in ordered]
    y_tol = max(3.0, sorted(heights)[len(heights) // 2] * 0.45)

    lines_grouped: list[list[TextSpan]] = []
    for sp in ordered:
        ymid = (sp.y0 + sp.y1) / 2.0
        placed = False
        for grp in reversed(lines_grouped[-3:]):
            g_ymid = sum((c.y0 + c.y1) / 2.0 for c in grp) / len(grp)
            if abs(ymid - g_ymid) <= y_tol:
                grp.append(sp)
                placed = True
                break
        if not placed:
            lines_grouped.append([sp])

    out: list[LayoutLine] = []
    for grp in lines_grouped:
        grp.sort(key=lambda s: s.x0)
        text = sanitize_text(" ".join(s.text.strip() for s in grp if s.text.strip()))
        if not text:
            continue
        char_weighted = sum(s.font_size * max(1, len(s.text.strip())) for s in grp)
        total_chars = sum(max(1, len(s.text.strip())) for s in grp)
        out.append(
            LayoutLine(
                text=text,
                x0=min(s.x0 for s in grp),
                y0=min(s.y0 for s in grp),
                x1=max(s.x1 for s in grp),
                y1=max(s.y1 for s in grp),
                font_size=round(char_weighted / max(1, total_chars), 2),
                is_bold=any(s.is_bold for s in grp),
                page_num=grp[0].page_num,
                column_idx=column_idx,
            )
        )
    return out


def parse_pdf_layout(raw_bytes: bytes, filename: str) -> DocumentLayout:
    """Extract spatially ordered text lines and typographic metadata via PyMuPDF."""
    try:
        import pymupdf
    except ImportError:
        return _fallback_pypdf(raw_bytes, filename)

    warnings: list[str] = []
    all_lines: list[LayoutLine] = []
    font_counter: Counter[float] = Counter()
    max_font = 10.0
    multi_col = False
    page_count = 1

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        page_count = len(doc)
        for page_idx, page in enumerate(doc):
            page_dict = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
            page_width = float(page.rect.width)
            spans: list[TextSpan] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for sp in line.get("spans", []):
                        txt = sp.get("text", "")
                        if not txt or not txt.strip():
                            continue
                        bbox = sp.get("bbox", (0.0, 0.0, 0.0, 0.0))
                        fsize = round(float(sp.get("size", 10.0)), 1)
                        flags = int(sp.get("flags", 0))
                        font_name = str(sp.get("font", "")).lower()
                        is_bold = bool(flags & 16) or ("bold" in font_name) or ("black" in font_name)
                        spans.append(
                            TextSpan(
                                text=txt,
                                x0=float(bbox[0]),
                                y0=float(bbox[1]),
                                x1=float(bbox[2]),
                                y1=float(bbox[3]),
                                font_size=fsize,
                                is_bold=is_bold,
                                page_num=page_idx,
                            )
                        )
                        font_counter[fsize] += len(txt.strip())
                        if fsize > max_font:
                            max_font = fsize

            fragments = _merge_adjacent_spans_on_rows(spans)
            split_x = _detect_column_split(fragments, page_width)
            if split_x is not None:
                multi_col = True
                # Keep top full-width banner lines (e.g. centered name/contact header) first
                top_banners = [f for f in fragments if f.y0 < 120 and f.x0 < split_x and f.x1 > split_x]
                left_frags = [f for f in fragments if f not in top_banners and f.x1 <= split_x + 4]
                right_frags = [f for f in fragments if f not in top_banners and f not in left_frags]
                all_lines.extend(_fragments_to_lines(top_banners, column_idx=0))
                all_lines.extend(_fragments_to_lines(left_frags, column_idx=0))
                all_lines.extend(_fragments_to_lines(right_frags, column_idx=1))
            else:
                all_lines.extend(_fragments_to_lines(fragments, column_idx=0))
        doc.close()
    except Exception as exc:
        logger.warning("PyMuPDF failed on %s (%s); falling back to pypdf", filename, exc)
        return _fallback_pypdf(raw_bytes, filename)

    body_font = font_counter.most_common(1)[0][0] if font_counter else 10.0
    full_text = "\n".join(ln.text for ln in all_lines)
    if len(full_text.strip()) < 40:
        warnings.append("Minimal extractable text detected (scanned image PDF or empty document).")

    return DocumentLayout(
        filename=filename,
        full_text=full_text,
        lines=all_lines,
        body_font_size=body_font,
        max_font_size=max_font,
        page_count=page_count,
        is_multi_column=multi_col,
        warnings=warnings,
    )


def _fallback_pypdf(raw_bytes: bytes, filename: str) -> DocumentLayout:
    from pypdf import PdfReader

    warnings = ["PyMuPDF unavailable; used linear pypdf fallback."]
    pages_text: list[str] = []
    page_count = 1
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        page_count = len(reader.pages)
        for p in reader.pages:
            t = p.extract_text()
            if t:
                pages_text.append(t)
    except Exception as exc:
        logger.error("Fallback pypdf failed on %s: %s", filename, exc)
        warnings.append(f"PDF extraction failed: {exc}")

    cleaned = sanitize_text("\n".join(pages_text))
    lines = [
        LayoutLine(text=ln, x0=0, y0=float(idx * 12), x1=500, y1=float(idx * 12 + 10), font_size=10.0)
        for idx, ln in enumerate(cleaned.splitlines())
    ]
    return DocumentLayout(
        filename=filename,
        full_text=cleaned,
        lines=lines,
        page_count=page_count,
        warnings=warnings,
    )
