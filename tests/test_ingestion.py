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
