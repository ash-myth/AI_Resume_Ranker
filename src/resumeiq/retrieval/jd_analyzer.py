from __future__ import annotations

import re

from resumeiq.extraction.gliner_extractor import extract_competencies_from_text, normalize_skill_key
from resumeiq.schemas import JobSpec, SeniorityTier

_NICE_TO_HAVE_HEADER_RE = re.compile(
    r"\b(?:nice\s+to\s+have|preferred|bonus|good\s+to\s+have|optional|plus|desired)\b",
    re.I,
)
_CLAUSE_SPLIT_RE = re.compile(r"[\n;]+|(?<=\.)\s+")
_BOILERPLATE_RE = re.compile(
    r"^(?:about\s+(?:us|the\s+company)|equal\s+opportunity|benefits|location|compensation|salary|stipend|perks|selection\s+process)\b",
    re.I,
)


def _infer_seniority(jd_text: str) -> tuple[SeniorityTier, float]:
    low = jd_text.lower()
    min_yrs = 0.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:\+|-\s*\d+)?\s*years?\s+(?:of\s+)?experience", low)
    if m:
        min_yrs = float(m.group(1))

    if re.search(r"\b(?:intern|internship|fresher|entry[\-\s]level|graduate|0\s*-\s*[12]\s*years?)\b", low):
        return "intern_entry", min_yrs
    if re.search(r"\b(?:senior|lead|staff|principal|architect|manager)\b", low) or min_yrs >= 4.0:
        return "senior_lead", min_yrs
    if min_yrs >= 2.0:
        return "mid_level", min_yrs
    return "intern_entry", min_yrs


def _extract_requirement_clauses(jd_text: str, must_have_skills: list[str]) -> list[str]:
    clauses: list[str] = []
    for raw in _CLAUSE_SPLIT_RE.split(jd_text):
        s = raw.strip().lstrip("•-*–−# ").strip()
        if len(s) < 14 or _BOILERPLATE_RE.match(s):
            continue
        if re.match(r"^(?:\d+\.|[A-F]\.)\s*(?:role overview|key responsibilities|selection process|key performance|preferred skills)\b", s, re.I):
            continue
        clauses.append(s[:280])
    if must_have_skills:
        skill_clause = f"Required competencies: {', '.join(must_have_skills[:25])}"
        return [skill_clause] + clauses[:22]
    return clauses[:24] if clauses else [jd_text[:400]]


def analyze_jd(
    jd_text: str,
    title: str = "Target Role",
    seniority_override: SeniorityTier | None = None,
) -> JobSpec:
    """Dynamically extract JD seniority, requirement clauses, and open-vocabulary skills via GLiNER."""
    inferred_tier, min_yrs = _infer_seniority(jd_text)
    tier = seniority_override or inferred_tier

    must_have: list[str] = []
    nice_to_have: list[str] = []
    seen_keys: set[str] = set()

    must_clauses: list[str] = []
    nice_clauses: list[str] = []
    in_preferred_block = False

    for raw_clause in _CLAUSE_SPLIT_RE.split(jd_text):
        s = raw_clause.strip()
        if not s or _BOILERPLATE_RE.match(s.lstrip("•-*–−# ").strip()):
            continue
        if _NICE_TO_HAVE_HEADER_RE.search(s):
            in_preferred_block = True
        elif re.match(r"^(?:required|must\s+have|core|essential|responsibilities|looking\s+for)\b", s.lstrip("#* "), re.I):
            in_preferred_block = False

        if in_preferred_block:
            nice_clauses.append(s)
        else:
            must_clauses.append(s)

    # Batch GLiNER extraction over grouped must-have and nice-to-have text blocks
    for surface, _cat, _score in extract_competencies_from_text("\n".join(must_clauses)):
        k = normalize_skill_key(surface)
        if k and k not in seen_keys:
            seen_keys.add(k)
            must_have.append(surface)

    for surface, _cat, _score in extract_competencies_from_text("\n".join(nice_clauses)):
        k = normalize_skill_key(surface)
        if k and k not in seen_keys:
            seen_keys.add(k)
            nice_to_have.append(surface)

    return JobSpec(
        title=title,
        seniority_tier=tier,
        must_have_skills=must_have,
        nice_to_have_skills=nice_to_have,
        requirement_clauses=_extract_requirement_clauses(jd_text, must_have),
        min_years_experience=min_yrs,
        raw_text=jd_text,
    )
