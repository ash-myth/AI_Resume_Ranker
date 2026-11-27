from __future__ import annotations

import pymupdf

from resumeiq.ingestion import parse_document
from resumeiq.ingestion.cleaner import sanitize_text


def test_sanitizer_removes_pdf_icon_artifacts():
    raw = "/ne +91-9205417995 Linkedin /gtb Github\n2 nd semester | 8.02 SGPA"
    cleaned = sanitize_text(raw)
    assert "/ne" not in cleaned
    assert "/gtb" not in cleaned
    assert "2nd semester" in cleaned


def test_pymupdf_reconstructs_fragmented_word_boxes():
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Place individual words in separate boxes on the same baseline y=60
    page.insert_text((60, 60), "ARJUN", fontsize=22)
    page.insert_text((140, 60), "MEHTA", fontsize=22)
    page.insert_text((60, 90), "arjun.mehta@example.dev", fontsize=10)
    raw_pdf = doc.tobytes()
    doc.close()

    layout = parse_document(raw_pdf, filename="fragmented.pdf")
    assert "ARJUN MEHTA" in layout.full_text
    assert layout.lines[0].font_size >= 20.0


def test_pymupdf_orders_two_column_layout_left_before_right():
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Left sidebar (x=30..180)
    for idx, txt in enumerate(["MANISH", "imanish@example.dev", "EDUCATION", "B.Tech CSE", "7.43 CGPA", "SKILLS", "React, Node.js"]):
        page.insert_text((30, 140 + idx * 20), txt, fontsize=16 if idx == 0 else 10)
    # Right main column (x=240..540), placed FIRST in PDF stream at top y=140
    for idx, txt in enumerate(["EXPERIENCE", "Web Development Internship", "Built REST APIs", "PROJECTS", "Portal App", "React frontend", "MongoDB"]):
        page.insert_text((240, 140 + idx * 20), txt, fontsize=10)

    raw_pdf = doc.tobytes()
    doc.close()

    layout = parse_document(raw_pdf, filename="twocol.pdf")
    assert layout.is_multi_column is True
    assert layout.full_text.index("MANISH") < layout.full_text.index("Web Development Internship")


def test_pymupdf_splits_tight_two_column_gutter_without_row_fusion():
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    left_rows = [
        ("WORK EXPERIENCE", True),
        ("Data Analytics Intern", True),
        ("IBM SkillsBuild - CSRBOX 06/2024 - 08/2024", False),
        ("Analyzed dataset trends", False),
        ("EDUCATION", True),
        ("Class XII School", False),
        ("2022 - 2023 83%", False),
    ]
    right_rows = [
        ("TECHNICAL SKILLS", True),
        ("Python, SQL, Pandas, Excel", False),
        ("Machine Learning, Scikit-learn", False),
        ("PROJECTS", True),
        ("Smart Resume Analyzer", True),
        ("Python, Streamlit, NLP", False),
        ("Built ranking pipeline", False),
    ]
    for idx, (txt, bold) in enumerate(left_rows):
        page.insert_text((36, 130 + idx * 22), txt, fontsize=10, fontname="helv" if not bold else "hebo")
    for idx, (txt, bold) in enumerate(right_rows):
        # Tight 7pt gutter past wide left lines
        page.insert_text((260, 130 + idx * 22), txt, fontsize=10, fontname="helv" if not bold else "hebo")

    raw_pdf = doc.tobytes()
    doc.close()

    layout = parse_document(raw_pdf, filename="tight_twocol.pdf")
    assert layout.is_multi_column is True
    assert "WORK EXPERIENCE TECHNICAL SKILLS" not in layout.full_text
    assert layout.full_text.index("EDUCATION") < layout.full_text.index("TECHNICAL SKILLS")


def test_markdown_to_layout_lines_preserves_headings_and_bullets():
    from resumeiq.ingestion.vlm_ocr import markdown_to_layout_lines

    md = (
        "```markdown\n"
        "# Priya Nair\n"
        "priya@example.com\n"
        "## EXPERIENCE\n"
        "**Backend Intern** — 05/2024 - 08/2024\n"
        "- Built **FastAPI** microservices reducing p95 latency by 35%.\n"
        "```"
    )
    lines = markdown_to_layout_lines(md)
    texts = [ln.text for ln in lines]
    assert texts[0] == "Priya Nair"
    assert lines[0].is_bold is True
    assert lines[0].font_size >= 18.0
    assert "EXPERIENCE" in texts
    exp_line = next(ln for ln in lines if ln.text == "EXPERIENCE")
    assert exp_line.is_bold is True
    assert any(t.startswith("• Built FastAPI microservices") for t in texts)


def test_auto_mode_skips_ocr_on_digital_pdf_and_upgrades_scanned_pdf(monkeypatch):
    from resumeiq.ingestion import loader

    calls: list[str] = []

    def fake_ocr(raw_bytes: bytes, filename: str, vision_model: str | None = None):
        from resumeiq.schemas import DocumentLayout, LayoutLine

        calls.append(filename)
        return DocumentLayout(
            filename=filename,
            full_text="Aarav Sharma\nEXPERIENCE\nML Engineer 01/2023 - 01/2025\nBuilt PyTorch pipelines.",
            lines=[
                LayoutLine(text="Aarav Sharma", x0=0, y0=0, x1=200, y1=18, font_size=18.0, is_bold=True),
                LayoutLine(text="EXPERIENCE", x0=0, y0=25, x1=200, y1=38, font_size=13.0, is_bold=True),
            ],
            extraction_method="vision_ocr:llama-3.2-11b-vision-instruct",
        )

    monkeypatch.setattr(loader, "parse_with_vision_ocr", fake_ocr)

    # 1. Clean digital PDF should NOT call Vision-OCR in auto mode
    digital_doc = pymupdf.open()
    p1 = digital_doc.new_page()
    p1.insert_text((40, 60), "Rohan Verma\nrohan@example.com\nEXPERIENCE\nSoftware Engineer building Python APIs at Scale.", fontsize=11)
    digital_bytes = digital_doc.tobytes()
    digital_doc.close()

    digital_layout = parse_document(digital_bytes, filename="digital.pdf", ingestion_mode="auto", use_vision_ocr=True)
    assert calls == []
    assert digital_layout.extraction_method == "deterministic"

    # 2. Blank / scanned-like PDF (<40 chars) SHOULD auto-route to Vision-OCR
    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_bytes = blank_doc.tobytes()
    blank_doc.close()

    scanned_layout = parse_document(blank_bytes, filename="scanned.pdf", ingestion_mode="auto", use_vision_ocr=True)
    assert calls == ["scanned.pdf"]
    assert scanned_layout.extraction_method.startswith("vision_ocr:")
    assert "Aarav Sharma" in scanned_layout.full_text


def test_call_chat_with_retry_handles_rate_limit(monkeypatch):
    from types import SimpleNamespace

    import httpx
    from openai import RateLimitError

    from resumeiq.llm import client as llm_client

    attempts = {"count": 0}
    monkeypatch.setattr(llm_client.time, "sleep", lambda _s: None)

    class FakeCompletions:
        def create(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 2:
                req = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
                resp = httpx.Response(429, request=req, headers={"retry-after": "0.1"})
                raise RateLimitError("Rate limited", response=resp, body=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OK OCR"))])

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    out = llm_client.call_chat_with_retry(
        fake_openai,  # type: ignore[arg-type]
        model="meta/llama-3.2-11b-vision-instruct",
        messages=[{"role": "user", "content": "hi"}],
        max_retries=2,
    )
    assert attempts["count"] == 2
    assert out == "OK OCR"


def test_image_upload_graceful_when_vision_disabled():
    layout = parse_document(b"\x89PNG\r\n\x1a\n", filename="resume_scan.png", ingestion_mode="auto", use_vision_ocr=False)
    assert layout.full_text == ""
    assert any("Vision-OCR is disabled" in w for w in layout.warnings)


def test_normalize_image_bytes_downscales_oversized_png():
    import base64

    from resumeiq.ingestion.vlm_ocr import _normalize_image_bytes

    doc = pymupdf.open()
    p = doc.new_page(width=2400, height=3200)
    p.insert_text((100, 150), "Large Scanned Resume", fontsize=36)
    huge_png = p.get_pixmap(dpi=100).tobytes("png")
    doc.close()

    b64, mime = _normalize_image_bytes(huge_png, filetype=".png", max_dim=1680)
    assert mime == "image/jpeg"
    decoded = pymupdf.open(stream=base64.b64decode(b64), filetype="jpeg")
    assert max(decoded[0].rect.width, decoded[0].rect.height) <= 1680
    decoded.close()
