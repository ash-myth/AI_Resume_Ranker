from __future__ import annotations

import io
from collections import Counter

from resumeiq.ingestion.cleaner import sanitize_text
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import DocumentLayout, LayoutLine

logger = get_logger(__name__)


def parse_docx_layout(raw_bytes: bytes, filename: str) -> DocumentLayout:
    from docx import Document

    lines: list[LayoutLine] = []
    font_counter: Counter[float] = Counter()
    max_font = 10.0
    warnings: list[str] = []

    try:
        doc = Document(io.BytesIO(raw_bytes))
        y_cursor = 0.0

        for section in doc.sections:
            for p in section.header.paragraphs:
                txt = sanitize_text(p.text)
                if txt:
                    lines.append(
                        LayoutLine(
                            text=txt, x0=0, y0=y_cursor, x1=500, y1=y_cursor + 12,
                            font_size=11.0, is_bold=True,
                        )
                    )
                    y_cursor += 14.0

        for p in doc.paragraphs:
            txt = sanitize_text(p.text)
            if not txt:
                continue
            sizes = [r.font.size.pt for r in p.runs if r.font.size is not None]
            bold_runs = sum(len(r.text) for r in p.runs if r.bold)
            total_chars = max(1, sum(len(r.text) for r in p.runs))
            fsize = round(sum(sizes) / len(sizes), 1) if sizes else 10.5
            is_bold = bold_runs >= total_chars * 0.5

            font_counter[fsize] += len(txt)
            if fsize > max_font:
                max_font = fsize

            for subline in txt.splitlines():
                lines.append(
                    LayoutLine(
                        text=subline, x0=0, y0=y_cursor, x1=500, y1=y_cursor + fsize,
                        font_size=fsize, is_bold=is_bold,
                    )
                )
                y_cursor += fsize + 2.0

        for table in doc.tables:
            for row in table.rows:
                cells = [sanitize_text(c.text).replace("\n", " ") for c in row.cells]
                cells = [c for c in cells if c]
                if cells:
                    row_txt = " | ".join(dict.fromkeys(cells))
                    lines.append(
                        LayoutLine(
                            text=row_txt, x0=0, y0=y_cursor, x1=500, y1=y_cursor + 10,
                            font_size=10.0,
                        )
                    )
                    y_cursor += 12.0
    except Exception as exc:
        logger.error("DOCX parsing failed for %s: %s", filename, exc)
        warnings.append(f"DOCX extraction error: {exc}")

    body_font = font_counter.most_common(1)[0][0] if font_counter else 10.5
    return DocumentLayout(
        filename=filename,
        full_text="\n".join(ln.text for ln in lines),
        lines=lines,
        body_font_size=body_font,
        max_font_size=max_font,
        warnings=warnings,
    )
