from __future__ import annotations

import re
from functools import lru_cache

from resumeiq.config import get_settings
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import SkillMatch

logger = get_logger(__name__)

_LABELS = ["technical skill", "tool or software", "domain methodology", "certification"]
_LABEL_TO_CATEGORY = {
    "technical skill": "technical_skill",
    "tool or software": "tool_or_software",
    "domain methodology": "methodology",
    "certification": "certification",
}
_PROVEN_SECTIONS = {"experience", "internships", "projects", "certifications"}

_GENERIC_NOISE = {
    "skill", "skills", "technical skill", "technical skills", "tool", "tools",
    "software", "technology", "technologies", "platform", "platforms", "framework",
    "frameworks", "library", "libraries", "methodology", "methodologies", "concept",
    "concepts", "system", "systems", "experience", "project", "projects", "work",
    "knowledge", "understanding", "ability", "familiarity", "proficiency", "data",
    "engineering", "development", "management", "analysis", "analytics", "design",
    "testing", "deployment", "monitoring", "security", "cloud", "infrastructure",
    "automation", "networking", "database", "databases", "scripting", "programming",
    "languages", "language", "certification", "certifications", "degree", "bachelor",
    "b.tech", "m.tech", "b.e", "mca", "computer science", "information technology",
}


def normalize_skill_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\+\.\#/\- ]", " ", text.lower())).strip()


def _clean_entity_text(raw: str) -> str:
    cleaned = raw.strip(" \t\n\r.,;:|•-*()[]{}\"'")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _is_valid_competency(text: str) -> bool:
    if not text or len(text) < 2 or len(text) > 48:
        return False
    low = text.lower()
    if low in _GENERIC_NOISE:
        return False
    if len(low.split()) > 5:
        return False
    if re.fullmatch(r"[\d\W]+", text):
        return False
    return True


def _chunk_text(text: str, max_chars: int = 950) -> list[str]:
    """Split long sections on line boundaries so GLiNER never truncates at token 384."""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if cur_len + len(s) + 1 > max_chars and cur:
            chunks.append("\n".join(cur))
            cur = [s]
            cur_len = len(s)
        else:
            cur.append(s)
            cur_len += len(s) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


@lru_cache(maxsize=1)
def _load_gliner():
    from gliner import GLiNER

    settings = get_settings()
    device = settings.resolve_device()
    model = GLiNER.from_pretrained(settings.gliner_model)
    if device == "cuda":
        model = model.to("cuda")
        if settings.use_fp16:
            model = model.half()
    logger.info("Loaded GLiNER %s on %s", settings.gliner_model, device)
    return model, device


def extract_competencies_from_text(text: str, threshold: float | None = None) -> list[tuple[str, str, float]]:
    """Run zero-shot GLiNER entity extraction returning (surface_text, category, score)."""
    if not text or not text.strip():
        return []
    settings = get_settings()
    thresh = threshold if threshold is not None else settings.gliner_threshold
    model, _ = _load_gliner()

    results: list[tuple[str, str, float]] = []
    for chunk in _chunk_text(text):
        entities = model.predict_entities(chunk, _LABELS, threshold=thresh)
        for ent in entities:
            surface = _clean_entity_text(str(ent.get("text", "")))
            if not _is_valid_competency(surface):
                continue
            cat = _LABEL_TO_CATEGORY.get(str(ent.get("label", "")), "technical_skill")
            score = round(float(ent.get("score", 0.5)), 3)
            results.append((surface, cat, score))
    return results


def extract_skills_open_vocab(
    sections: dict[str, str],
    full_text: str,
) -> list[SkillMatch]:
    """Extract open-vocabulary skills across resume sections with proof-tier provenance."""
    found: dict[str, SkillMatch] = {}
    scan_order = [
        "experience", "internships", "projects", "certifications",
        "skills", "summary", "education", "header",
    ]
    ordered_sections = [(s, sections[s]) for s in scan_order if s in sections and sections[s].strip()]
    if not ordered_sections:
        ordered_sections = [("general", full_text)]

    for sec_name, sec_text in ordered_sections:
        # Skip pure school/degree metadata when extracting tools unless no other sections exist
        if sec_name in {"education", "header"} and len(ordered_sections) > 2:
            continue
        is_proven = sec_name in _PROVEN_SECTIONS
        entities = extract_competencies_from_text(sec_text)
        for surface, cat, conf in entities:
            key = normalize_skill_key(surface)
            if not key:
                continue
            if key not in found:
                found[key] = SkillMatch(
                    canonical_name=surface,
                    category=cat,  # type: ignore[arg-type]
                    confidence=conf,
                    evidence_section=sec_name,
                    proven_in_experience_or_projects=is_proven,
                    evidence_weight=1.0 if is_proven else 0.45,
                )
            else:
                if is_proven and not found[key].proven_in_experience_or_projects:
                    found[key].proven_in_experience_or_projects = True
                    found[key].evidence_weight = 1.0
                    found[key].evidence_section = sec_name
                if conf > found[key].confidence:
                    found[key].confidence = conf

    return sorted(found.values(), key=lambda m: (m.category, m.canonical_name.lower()))
