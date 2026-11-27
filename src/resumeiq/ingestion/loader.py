from __future__ import annotations

import time
from pathlib import Path
from typing import BinaryIO, Literal

from resumeiq.ingestion.cleaner import sanitize_text
from resumeiq.ingestion.docx_parser import parse_docx_layout
from resumeiq.ingestion.pdf_parser import parse_pdf_layout
from resumeiq.ingestion.vlm_ocr import parse_with_vision_ocr
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import DocumentLayout, LayoutLine

logger = get_logger(__name__)

IngestionMode = Literal["auto", "vision_ocr", "deterministic"]
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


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


def _needs_ocr_fallback(layout: DocumentLayout) -> bool:
    if len(layout.full_text.strip()) < 40:
        return True
    return any("minimal extractable text" in w.lower() for w in layout.warnings)


def parse_document(
    source: bytes | str | Path | BinaryIO,
    filename: str | None = None,
    ingestion_mode: IngestionMode = "auto",
    use_vision_ocr: bool = False,
    vision_model: str | None = None,
) -> DocumentLayout:
    """Parse PDF, DOCX, TXT, or resume images into a spatially ordered DocumentLayout."""
    if filename is None:
        filename = Path(source).name if isinstance(source, (str, Path)) else getattr(source, "name", "resume.txt")

    raw_bytes = _read_bytes(source)
    ext = Path(filename).suffix.lower()
    t0 = time.perf_counter()

    if ext in _IMAGE_EXTS:
        if ingestion_mode == "deterministic" or not use_vision_ocr:
            logger.info("[INGEST] %s | route=skipped_image | Vision-OCR disabled", filename)
            return DocumentLayout(
                filename=filename,
                full_text="",
                lines=[],
                extraction_method="deterministic",
                warnings=["Image resume uploaded while Vision-OCR is disabled."],
            )
        try:
            ocr_layout = parse_with_vision_ocr(raw_bytes, filename=filename, vision_model=vision_model)
            logger.info(
                "[INGEST] %s | route=%s | image chars=%d (%.0f ms)",
                filename,
                ocr_layout.extraction_method,
                len(ocr_layout.full_text),
                (time.perf_counter() - t0) * 1000.0,
            )
            return ocr_layout
        except Exception as exc:
            logger.warning("Vision-OCR failed on image %s (%s)", filename, exc)
            return DocumentLayout(
                filename=filename,
                full_text="",
                lines=[],
                extraction_method="vision_ocr_failed",
                warnings=[f"Vision-OCR failed on image: {exc}"],
            )

    if ext == ".pdf":
        if ingestion_mode == "vision_ocr" and use_vision_ocr:
            try:
                ocr_layout = parse_with_vision_ocr(raw_bytes, filename=filename, vision_model=vision_model)
                if len(ocr_layout.full_text.strip()) >= 20:
                    logger.info(
                        "[INGEST] %s | mode=vision_ocr | route=%s | pages=%d chars=%d (%.0f ms)",
                        filename,
                        ocr_layout.extraction_method,
                        ocr_layout.page_count,
                        len(ocr_layout.full_text),
                        (time.perf_counter() - t0) * 1000.0,
                    )
                    return ocr_layout
            except Exception as exc:
                logger.warning("Vision-OCR failed on %s (%s); falling back to PyMuPDF", filename, exc)
                fallback = parse_pdf_layout(raw_bytes, filename)
                fallback.warnings.append(f"Vision-OCR unavailable ({exc}); used PyMuPDF fallback.")
                return fallback

        layout = parse_pdf_layout(raw_bytes, filename)
        if ingestion_mode == "auto" and use_vision_ocr and _needs_ocr_fallback(layout):
            logger.info(
                "[INGEST] %s | mode=auto | PyMuPDF got %d chars (<40) -> upgrading to Vision-OCR",
                filename,
                len(layout.full_text.strip()),
            )
            try:
                ocr_layout = parse_with_vision_ocr(raw_bytes, filename=filename, vision_model=vision_model)
                if len(ocr_layout.full_text.strip()) > len(layout.full_text.strip()):
                    ocr_layout.warnings.append("Auto-routed scanned/low-text PDF to NVIDIA Vision-OCR fallback.")
                    logger.info(
                        "[INGEST] %s | route=%s | pages=%d chars=%d (%.0f ms)",
                        filename,
                        ocr_layout.extraction_method,
                        ocr_layout.page_count,
                        len(ocr_layout.full_text),
                        (time.perf_counter() - t0) * 1000.0,
                    )
                    return ocr_layout
            except Exception as exc:
                logger.warning("Auto Vision-OCR fallback failed on %s (%s)", filename, exc)
                layout.warnings.append(f"Vision-OCR fallback skipped ({exc}).")
        logger.info(
            "[INGEST] %s | mode=%s | route=pymupdf (%s) | pages=%d chars=%d (%.0f ms)",
            filename,
            ingestion_mode,
            "2-col" if layout.is_multi_column else "1-col",
            layout.page_count,
            len(layout.full_text),
            (time.perf_counter() - t0) * 1000.0,
        )
        return layout

    if ext in {".docx", ".doc"}:
        layout = parse_docx_layout(raw_bytes, filename)
        logger.info("[INGEST] %s | route=docx | chars=%d (%.0f ms)", filename, len(layout.full_text), (time.perf_counter() - t0) * 1000.0)
        return layout
    layout = _parse_txt_layout(raw_bytes, filename)
    logger.info("[INGEST] %s | route=txt | chars=%d (%.0f ms)", filename, len(layout.full_text), (time.perf_counter() - t0) * 1000.0)
    return layout
