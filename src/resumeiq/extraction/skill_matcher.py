from __future__ import annotations

import re

from resumeiq.extraction.ontology import get_ontology_index, norm_skill_token
from resumeiq.schemas import SkillMatch

_SINGLE_CHAR_WHITELIST = {"c", "r"}
_SHORT_LOWER_SENSITIVE = {"go", "c", "r", "ai", "ml"}
_PROVEN_SECTIONS = {"experience", "internships", "projects", "certifications"}


def _scan_tokens_against_ontology(
    tokens: list[str],
    raw_tokens: list[str],
    sec_name: str,
    entries: dict[str, dict],
    lookup: dict[str, str],
    found: dict[str, SkillMatch],
) -> None:
    n_tok = len(tokens)
    matched_spans: set[int] = set()
    is_proven = sec_name in _PROVEN_SECTIONS

    for n in range(4, 0, -1):
        for i in range(n_tok - n + 1):
            span_idx = set(range(i, i + n))
            if span_idx.issubset(matched_spans) and n < 3:
                continue
            gram = " ".join(tokens[i: i + n])
            if len(gram) == 1 and gram not in _SINGLE_CHAR_WHITELIST:
                continue
            if gram not in lookup:
                continue

            if gram in _SHORT_LOWER_SENSITIVE:
                has_upper = any(rt.lower() == gram and (rt[0].isupper() or rt.isupper()) for rt in raw_tokens)
                if not has_upper and sec_name != "skills":
                    continue

            canon_key = lookup[gram]
            meta = entries[canon_key]
            canon_name = meta["canonical"]
            match_type = "exact" if gram == canon_key else "synonym"

            if canon_name not in found:
                found[canon_name] = SkillMatch(
                    canonical_name=canon_name,
                    category=meta["category"],  # type: ignore[arg-type]
                    match_type=match_type,  # type: ignore[arg-type]
                    confidence=1.0 if match_type == "exact" else 0.95,
                    evidence_section=sec_name,
                    proven_in_experience_or_projects=is_proven,
                    evidence_weight=1.0 if is_proven else 0.45,
                )
            elif is_proven and not found[canon_name].proven_in_experience_or_projects:
                found[canon_name].proven_in_experience_or_projects = True
                found[canon_name].evidence_weight = 1.0
                found[canon_name].evidence_section = sec_name

            matched_spans.update(span_idx)


def extract_skills_from_sections(
    sections: dict[str, str],
    full_text: str,
) -> list[SkillMatch]:
    """Extract canonical skills with exact/synonym provenance and proof-tier weighting."""
    entries, lookup = get_ontology_index()
    found: dict[str, SkillMatch] = {}

    scan_order = [
        "experience", "internships", "projects", "certifications",
        "skills", "summary", "education", "header",
    ]
    ordered_sections = [(s, sections[s]) for s in scan_order if s in sections and sections[s].strip()]
    if not ordered_sections:
        ordered_sections = [("general", full_text)]

    for sec_name, sec_text in ordered_sections:
        norm_txt = norm_skill_token(sec_text)
        tokens = [t for t in norm_txt.split() if t]
        raw_tokens = re.findall(r"[A-Za-z0-9\+\.\#/]+", sec_text)
        _scan_tokens_against_ontology(tokens, raw_tokens, sec_name, entries, lookup, found)

        # Second pass expanding hyphens ('Sentence-Transformers' -> 'Sentence Transformers')
        if "-" in norm_txt:
            expanded_tokens = [t for t in norm_txt.replace("-", " ").split() if t]
            _scan_tokens_against_ontology(expanded_tokens, raw_tokens, sec_name, entries, lookup, found)

    return sorted(found.values(), key=lambda m: (m.category, m.canonical_name.lower()))
