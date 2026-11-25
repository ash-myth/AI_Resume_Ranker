from __future__ import annotations

import re

from resumeiq.schemas import EducationEntry

_DEGREE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("PhD", re.compile(r"\b(?:ph\.?\s*d|doctorate|doctoral|d\.?\s*sc)\b", re.I)),
    ("Masters", re.compile(r"\b(?:m\.?\s*tech|m\.?\s*e\.?|m\.?\s*s\.?|m\.?\s*sc|mba|m\.?\s*com|mca|pgdm|master(?:'s|\s+of))\b", re.I)),
    ("Bachelors", re.compile(r"\b(?:b\.?\s*tech|b\.?\s*e\.?|b\.?\s*s\.?|b\.?\s*sc|b\.?\s*com|bba|bca|llb|mbbs|bachelor(?:'s|\s+of)?|graduation)\b", re.I)),
    ("Diploma", re.compile(r"\b(?:diploma|polytechnic|associate\s+degree)\b", re.I)),
]

_SECONDARY_LINE_RE = re.compile(r"\b(?:class\s*(?:x|xii|10|12)|10th|12th|secondary|icse|cbse|hbse|isc|high\s+school)\b", re.I)

# Do not cross pipe '|' separators and reject ordinal numbers like '2nd semester'
_LABELED_GPA_RE = re.compile(
    r"(?:cgpa|sgpa|gpa)\s*[:=\-\s]*(\d+(?:\.\d{1,3})?)(?!\s*(?:st|nd|rd|th)\b)(?:\s*/\s*(4(?:\.0)?|10(?:\.0)?))?",
    re.I,
)
_PRE_LABELED_GPA_RE = re.compile(
    r"\b(\d+(?:\.\d{1,3})?)(?!\s*(?:st|nd|rd|th)\b)\s*(?:cgpa|sgpa|gpa)",
    re.I,
)
_FRAC_GPA_RE = re.compile(r"\b(\d+(?:\.\d{1,2})?)\s*/\s*(4(?:\.0)?|10(?:\.0)?)\b")


def extract_education(education_text: str, full_text: str) -> tuple[str, list[EducationEntry], float | None, float | None]:
    """Extract highest degree tier, structured education entries, and averaged university GPA."""
    target = education_text if education_text.strip() else full_text
    highest = "Other"
    for level, pat in _DEGREE_RULES:
        if pat.search(target) or pat.search(full_text):
            highest = level
            break

    entries: list[EducationEntry] = []
    uni_gpas: list[tuple[float, float]] = []

    for line in target.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        is_secondary = bool(_SECONDARY_LINE_RE.search(line_s))

        deg = "Secondary" if is_secondary else "Other"
        if not is_secondary:
            for level, pat in _DEGREE_RULES:
                if pat.search(line_s):
                    deg = level
                    break

        line_gpas: list[tuple[float, float]] = []
        # Split on pipes so multi-semester lines ('1st semester | 8.65 SGPA | 2nd semester | 9.33 SGPA') parse per segment
        for segment in line_s.split("|"):
            seg = segment.strip()
            if not seg:
                continue
            m_lbl = _LABELED_GPA_RE.search(seg)
            m_pre = _PRE_LABELED_GPA_RE.search(seg)
            m_frac = _FRAC_GPA_RE.search(seg)

            if m_lbl:
                val = float(m_lbl.group(1))
                scale = float(m_lbl.group(2)) if m_lbl.group(2) else (4.0 if val <= 4.0 else 10.0)
                if 1.0 <= val <= scale:
                    line_gpas.append((val, scale))
            elif m_pre:
                val = float(m_pre.group(1))
                scale = 4.0 if val <= 4.0 else 10.0
                if 1.0 <= val <= scale:
                    line_gpas.append((val, scale))
            elif m_frac and not is_secondary:
                val = float(m_frac.group(1))
                scale = float(m_frac.group(2))
                if 1.0 <= val <= scale:
                    line_gpas.append((val, scale))

        if not is_secondary:
            uni_gpas.extend(line_gpas)

        first_gpa = line_gpas[0] if line_gpas else (None, None)
        norm_gpa = round(first_gpa[0] / first_gpa[1], 3) if (first_gpa[0] and first_gpa[1]) else None

        years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", line_s)]
        start_y = years[0] if len(years) >= 2 else None
        end_y = years[-1] if years else None

        if deg != "Other" or line_gpas:
            entries.append(
                EducationEntry(
                    degree_level=deg,  # type: ignore[arg-type]
                    gpa=round(first_gpa[0], 2) if first_gpa[0] is not None else None,
                    gpa_scale=first_gpa[1],
                    normalized_gpa=norm_gpa,
                    start_year=start_y,
                    end_year=end_y,
                )
            )

    avg_gpa: float | None = None
    avg_norm: float | None = None
    if uni_gpas:
        primary_scale = uni_gpas[0][1]
        norms = [v / s for v, s in uni_gpas]
        avg_norm = round(sum(norms) / len(norms), 3)
        avg_gpa = round(avg_norm * primary_scale, 2)

    return highest, entries, avg_gpa, avg_norm
