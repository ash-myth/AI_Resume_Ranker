from __future__ import annotations

import re

from resumeiq.schemas import DocumentLayout, LayoutLine

_PUNCT_CLEAN_RE = re.compile(r"^[•\-\d\.\s]+")


def _match_section_header(line: LayoutLine, body_font: float) -> str | None:
    txt = line.text.strip().rstrip(":").strip()
    if not txt or len(txt.split()) > 5:
        return None
    if txt.startswith(("•", "-", "*", "–", "−")) or txt.endswith("."):
        return None
    if re.search(r"\d", txt):
        return None

    clean = _PUNCT_CLEAN_RE.sub("", txt).strip()
    if not clean:
        return None
    if clean[0].islower() and not (line.is_bold or line.font_size >= body_font * 1.15):
        return None

    low = clean.lower()
    has_emphasis = (
        line.is_bold
        or line.font_size >= body_font * 1.08
        or clean.isupper()
        or (len(clean.split()) <= 2 and clean.istitle())
    )
    if not has_emphasis:
        return None

    if re.search(r"\b(?:summary|objective|about me)\b", low) or low == "profile":
        return "summary"
    if re.search(r"\binternships?\b", low):
        return "internships"
    if re.search(r"\b(?:experience|employment|work history|career history)\b", low):
        return "experience"
    if re.search(r"\bprojects?\b", low):
        return "projects"
    if re.search(r"\b(?:education|academic|academics|qualifications?)\b", low):
        return "education"
    if re.search(r"\b(?:skills?|competencies|technologies)\b", low) or "tools &" in low:
        return "skills"
    if re.search(r"\b(?:certifications?|licenses?|publications?|research)\b", low):
        return "certifications"
    if re.search(r"\b(?:achievements?|awards?|honors?|leadership|accomplishments?)\b", low):
        return "achievements"
    if re.search(r"\b(?:extracurricular|extra-curricular|activities|hobbies|interests|additional information)\b", low):
        return "extracurricular"
    return None


def segment_sections(layout: DocumentLayout) -> dict[str, list[LayoutLine]]:
    """Group layout lines into canonical resume sections."""
    sections: dict[str, list[LayoutLine]] = {"header": []}
    current = "header"

    for ln in layout.lines:
        matched = _match_section_header(ln, layout.body_font_size)
        if matched:
            current = matched
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(ln)

    return sections


def sections_to_text(section_lines: dict[str, list[LayoutLine]]) -> dict[str, str]:
    return {
        name: "\n".join(ln.text for ln in lines)
        for name, lines in section_lines.items()
        if lines
    }
