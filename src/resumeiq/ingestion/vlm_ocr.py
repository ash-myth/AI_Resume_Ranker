from __future__ import annotations

import base64
import re
import time
from pathlib import Path

from resumeiq.config import get_settings
from resumeiq.ingestion.cleaner import sanitize_text
from resumeiq.llm.client import build_vision_messages, call_chat_with_retry, resolve_openai_client
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import DocumentLayout, LayoutLine

logger = get_logger(__name__)

_IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_CODE_FENCE_RE = re.compile(r"^```(?:markdown|md|text)?\s*|\s*```$", re.I)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_FULL_BOLD_RE = re.compile(r"^\*\*(.+?)\*\*:?\s*$")
_INLINE_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_BULLET_RE = re.compile(r"^\s*[-*]\s+(.+)$")

_OCR_SYSTEM_PROMPT = (
    "You are a precise verbatim document OCR transcriber. "
    "Transcribe all readable text from this resume page image into clean Markdown in natural human reading order. "
    "Rules: "
    "1. If the page has two or more columns, transcribe the left column completely top-to-bottom before moving to the right column. "
    "2. Format the candidate name on page 1 as `# Name` and section headers as `## SECTION NAME`. "
    "3. Keep bullet points starting with `- ` and preserve exact dates, numbers, GPAs, percentages, links, emails, and technical terms verbatim. "
    "4. Output ONLY the transcribed resume text. Never add commentary, explanations, or invented information."
)


def _normalize_image_bytes(raw_bytes: bytes, filetype: str, max_dim: int = 1680) -> tuple[str, str]:
    """Resize large images cleanly and JPEG-encode oversized payloads for fast Vision-OCR."""
    import pymupdf

    if filetype == "pdf":
        raise ValueError("Use _render_inputs_to_images for PDF bytes.")

    try:
        img_doc = pymupdf.open(stream=raw_bytes, filetype=filetype.lstrip("."))
        try:
            page = img_doc[0]
            w, h = page.rect.width, page.rect.height
            scale = min(1.0, max_dim / max(w, h, 1.0))
            if scale < 1.0 or len(raw_bytes) > 1_200_000:
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                out_bytes = pix.tobytes("jpeg", jpg_quality=90)
                return base64.b64encode(out_bytes).decode("ascii"), "image/jpeg"
        finally:
            img_doc.close()
    except Exception:
        pass
    mime = _IMAGE_MIME_TYPES.get(f".{filetype.lstrip('.')}", "image/png")
    return base64.b64encode(raw_bytes).decode("ascii"), mime


def _render_inputs_to_images(raw_bytes: bytes, filename: str, dpi: int, max_pages: int) -> tuple[list[tuple[str, str]], int]:
    """Return list of (base64_payload, mime_type) and total page count."""
    ext = Path(filename).suffix.lower()
    if ext in _IMAGE_MIME_TYPES:
        b64, mime = _normalize_image_bytes(raw_bytes, filetype=ext)
        return [(b64, mime)], 1

    import pymupdf

    doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    total_pages = len(doc)
    images: list[tuple[str, str]] = []
    try:
        for idx, page in enumerate(doc):
            if idx >= max_pages:
                break
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            if max(pix.width, pix.height) > 1680:
                scale = 1680.0 / max(pix.width, pix.height)
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale * (dpi / 72.0), scale * (dpi / 72.0)), alpha=False)
            img_bytes = pix.tobytes("jpeg", jpg_quality=90) if (pix.width * pix.height) > 1_500_000 else pix.tobytes("png")
            mime = "image/jpeg" if img_bytes[:2] == b"\xff\xd8" else "image/png"
            images.append((base64.b64encode(img_bytes).decode("ascii"), mime))
    finally:
        doc.close()
    return images, total_pages


def markdown_to_layout_lines(markdown_text: str, page_num: int = 0) -> list[LayoutLine]:
    """Convert Vision-OCR Markdown into spatially styled LayoutLine entries for downstream sectioning."""
    cleaned = _CODE_FENCE_RE.sub("", markdown_text.strip()).strip()
    lines: list[LayoutLine] = []
    y_cursor = 20.0

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line or line in {"---", "***", "___"}:
            continue

        is_bold = False
        font_size = 10.0

        h_match = _MD_HEADING_RE.match(line)
        if h_match:
            level = len(h_match.group(1))
            line = h_match.group(2).strip()
            is_bold = True
            font_size = 18.0 if level == 1 else 13.0
        else:
            b_match = _FULL_BOLD_RE.match(line)
            if b_match:
                line = b_match.group(1).strip()
                is_bold = True
                font_size = 11.5

        b_bullet = _MD_BULLET_RE.match(line)
        if b_bullet:
            line = f"• {b_bullet.group(1).strip()}"

        line = _INLINE_BOLD_RE.sub(r"\1", line)
        line = sanitize_text(line)
        if not line:
            continue

        lines.append(
            LayoutLine(
                text=line,
                x0=36.0,
                y0=y_cursor,
                x1=550.0,
                y1=y_cursor + font_size + 2.0,
                font_size=font_size,
                is_bold=is_bold,
                page_num=page_num,
                column_idx=0,
            )
        )
        y_cursor += font_size + 6.0

    return lines


def parse_with_vision_ocr(
    raw_bytes: bytes,
    filename: str,
    vision_model: str | None = None,
) -> DocumentLayout:
    """Render PDF pages or image resumes and extract reading-order Markdown via NVIDIA NIM Vision-OCR."""
    settings = get_settings()
    images, total_pages = _render_inputs_to_images(
        raw_bytes,
        filename=filename,
        dpi=settings.ocr_render_dpi,
        max_pages=settings.ocr_max_pages,
    )
    if not images:
        return DocumentLayout(
            filename=filename,
            full_text="",
            lines=[],
            page_count=total_pages,
            extraction_method="vision_ocr",
            warnings=["No pages found to render for Vision-OCR."],
        )

    client, model_id = resolve_openai_client("nvidia", vision=True, model_override=vision_model)
    logger.info(
        "[OCR] %s | rendering %d/%d page(s) at %d DPI -> %s",
        filename,
        len(images),
        total_pages,
        settings.ocr_render_dpi,
        model_id,
    )
    all_lines: list[LayoutLine] = []
    warnings: list[str] = []
    if total_pages > settings.ocr_max_pages:
        warnings.append(f"Vision-OCR processed first {settings.ocr_max_pages} of {total_pages} pages.")

    for page_idx, (img_b64, mime_type) in enumerate(images):
        t_pg0 = time.perf_counter()
        prompt = (
            f"{_OCR_SYSTEM_PROMPT}\n\n"
            f"Document: {filename} (page {page_idx + 1} of {len(images)})."
        )
        messages = build_vision_messages(prompt, img_b64, mime_type=mime_type)
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if "nemotron" in model_id.lower() else None
        page_md = call_chat_with_retry(
            client,
            model=model_id,
            messages=messages,
            temperature=0.0,
            max_tokens=4096,
            extra_body=extra_body,
        )
        all_lines.extend(markdown_to_layout_lines(page_md, page_num=page_idx))
        logger.info(
            "[OCR] %s | page %d/%d transcribed (%d chars, %.0f ms)",
            filename,
            page_idx + 1,
            len(images),
            len(page_md),
            (time.perf_counter() - t_pg0) * 1000.0,
        )

    full_text = "\n".join(ln.text for ln in all_lines)
    max_font = max((ln.font_size for ln in all_lines), default=10.0)
    if len(full_text.strip()) < 20:
        warnings.append("Vision-OCR returned minimal readable text.")

    return DocumentLayout(
        filename=filename,
        full_text=full_text,
        lines=all_lines,
        body_font_size=10.0,
        max_font_size=max_font,
        page_count=total_pages,
        is_multi_column=False,
        extraction_method=f"vision_ocr:{model_id.split('/')[-1]}",
        warnings=warnings,
    )
