from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from resumeiq.ingestion.cleaner import sanitize_text
from resumeiq.ingestion.docx_parser import parse_docx_layout
from resumeiq.ingestion.pdf_parser import parse_pdf_layout
from resumeiq.schemas import DocumentLayout, LayoutLine


def _read_bytes(source: bytes | str | Path | BinaryIO) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    return data if isinstance(data, bytes) else data.encode("utf-8", errors="ignore")


def _parse_txt_layout(raw_bytes: bytes, filename: str) -> DocumentLayout:
    decoded = ""
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        decoded = raw_bytes.decode("utf-8", errors="ignore")

    cleaned = sanitize_text(decoded)
    lines = [
        LayoutLine(text=ln, x0=0, y0=float(i * 12), x1=500, y1=float(i * 12 + 10), font_size=10.0)
        for i, ln in enumerate(cleaned.splitlines())
    ]
    return DocumentLayout(filename=filename, full_text=cleaned, lines=lines)


def parse_document(source: bytes | str | Path | BinaryIO, filename: str | None = None) -> DocumentLayout:
    """Parse PDF, DOCX, or TXT into a spatially ordered DocumentLayout."""
    if filename is None:
        filename = Path(source).name if isinstance(source, (str, Path)) else getattr(source, "name", "resume.txt")

    raw_bytes = _read_bytes(source)
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return parse_pdf_layout(raw_bytes, filename)
    if ext in {".docx", ".doc"}:
        return parse_docx_layout(raw_bytes, filename)
    return _parse_txt_layout(raw_bytes, filename)
