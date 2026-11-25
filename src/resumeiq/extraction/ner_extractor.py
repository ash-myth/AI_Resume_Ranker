from __future__ import annotations

import re
from functools import lru_cache

from resumeiq.config import get_settings
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import ContactInfo, DocumentLayout, LayoutLine

logger = get_logger(__name__)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_LABELED_RE = re.compile(
    r"(?:phone|mobile|tel|cell|contact)\s*[:=\-]?\s*(\+?\d[\d\s\-\(\)\.]{8,17}\d)",
    re.I,
)
_PHONE_INTL_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{3,5}[\s\-]?\d{4,6}(?!\d)"
)
_URL_RE = re.compile(r"(?:https?://)?(?:www\.)?[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+", re.I)

_NON_NAME_WORDS = {
    "resume", "cv", "curriculum", "vitae", "profile", "summary", "objective",
    "education", "experience", "work", "internship", "internships", "skills",
    "technical", "projects", "certifications", "achievements", "awards",
    "languages", "hobbies", "interests", "contact", "email", "phone",
    "address", "linkedin", "github", "leetcode", "portfolio", "developer",
    "engineer", "aspiring", "student", "analyst", "scientist", "manager",
    "software", "web", "development", "data", "science", "machine", "learning",
    "computer", "btech", "b.tech", "university", "college", "school",
    "faridabad", "haryana", "india", "delhi", "kolkata", "bengaluru", "mumbai",
}


@lru_cache(maxsize=1)
def _load_ner_pipeline():
    settings = get_settings()
    try:
        from transformers import pipeline

        device_arg = 0 if settings.resolve_device() == "cuda" else -1
        return pipeline(
            "token-classification",
            model=settings.ner_model,
            aggregation_strategy="simple",
            device=device_arg,
        )
    except Exception as exc:
        logger.warning("Local transformer NER unavailable (%s); using layout+email heuristics.", exc)
        return None


def _extract_email_handle_tokens(email: str | None) -> set[str]:
    if not email or "@" not in email:
        return set()
    local = email.split("@", 1)[0].lower()
    # Split on separators and digits, keep alphabetic runs >= 3 chars
    raw_parts = re.split(r"[._\-\d]+", local)
    return {p for p in raw_parts if len(p) >= 3}


def _clean_candidate_name(raw: str) -> str:
    # Strip trailing pipes, bullets, or parenthetical tags
    cleaned = re.sub(r"[|•·].*$", "", raw).strip()
    cleaned = re.sub(r"[^A-Za-z\s\.\-']", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = cleaned.split()
    return " ".join(w.capitalize() if (w.isupper() or w.islower()) else w for w in words)


def _is_plausible_name(candidate: str) -> bool:
    if not candidate:
        return False
    words = candidate.split()
    if not (1 <= len(words) <= 4):
        return False
    if any(len(w) < 2 for w in words):
        return False
    lower_words = [w.lower().strip(".") for w in words]
    # Reject lines made mostly of section headers or job titles
    non_name_hits = sum(1 for w in lower_words if w in _NON_NAME_WORDS)
    if non_name_hits >= max(1, len(words)):
        return False
    if len(words) >= 2 and non_name_hits >= len(words) - 1:
        return False
    return all(w[0].isalpha() for w in words)


def extract_contacts(layout: DocumentLayout) -> ContactInfo:
    text = layout.full_text
    email_match = _EMAIL_RE.search(text)
    email = email_match.group(0).lower() if email_match else None

    phone: str | None = None
    m_lbl = _PHONE_LABELED_RE.search(text)
    if m_lbl:
        digits = re.sub(r"\D", "", m_lbl.group(1))
        if 10 <= len(digits) <= 15:
            phone = m_lbl.group(1).strip()

    if not phone:
        for m in _PHONE_INTL_RE.finditer(text):
            raw = m.group(0).strip()
            digits = re.sub(r"\D", "", raw)
            # Avoid matching years/dates like 2023-2027 or 20/05/2024
            if 10 <= len(digits) <= 15 and not re.search(r"\b20\d{2}\b", raw):
                phone = raw
                break

    linkedin = github = leetcode = kaggle = portfolio = None
    # Collapse line-wrapped URLs observed in multi-column PDFs (e.g., LinkedIn querystrings)
    compact = re.sub(r"\s+", " ", text)
    for m in _URL_RE.finditer(compact):
        url = m.group(0).rstrip(".,;)")
        low = url.lower()
        if "@" in low or "." not in low:
            continue
        if "linkedin.com" in low and not linkedin:
            linkedin = url.split("?")[0]
        elif "github.com" in low and not github:
            github = url
        elif "leetcode.com" in low and not leetcode:
            leetcode = url
        elif "kaggle.com" in low and not kaggle:
            kaggle = url
        elif low.startswith(("http://", "https://")) and not portfolio:
            portfolio = url

    return ContactInfo(
        email=email,
        phone=phone,
        linkedin=linkedin,
        github=github,
        leetcode=leetcode,
        kaggle=kaggle,
        portfolio=portfolio,
    )


def extract_candidate_name(
    layout: DocumentLayout,
    contacts: ContactInfo,
    use_ner: bool = True,
) -> tuple[str, float, str]:
    """Resolve candidate name via font-size prior, NER confirmation, and email alignment."""
    page0_lines = [ln for ln in layout.lines if ln.page_num == 0]
    if not page0_lines:
        page0_lines = layout.lines

    email_tokens = _extract_email_handle_tokens(contacts.email)
    body_font = max(1.0, layout.body_font_size)

    scored_candidates: list[tuple[float, str, str]] = []

    # Inspect top lines plus any prominent large-font lines on page 0
    candidate_pool: list[tuple[int, LayoutLine]] = []
    for idx, ln in enumerate(page0_lines):
        if idx < 22 or (ln.font_size / body_font) >= 1.35:
            candidate_pool.append((idx, ln))

    ner_persons: set[str] = set()
    if use_ner and page0_lines:
        ner = _load_ner_pipeline()
        if ner is not None:
            top_text = "\n".join(ln.text for ln in page0_lines[:15])
            try:
                entities = ner(top_text[:800])
                for ent in entities:
                    if ent.get("entity_group") == "PER" and ent.get("score", 0.0) >= 0.75:
                        word = ent.get("word", "").strip()
                        if len(word) >= 3:
                            ner_persons.add(word.lower())
            except Exception as exc:
                logger.debug("NER inference warning: %s", exc)

    for idx, ln in candidate_pool:
        txt = ln.text.strip()
        if _EMAIL_RE.search(txt) or "http" in txt.lower() or "linkedin.com" in txt.lower():
            continue
        if re.search(r"\d{4,}", txt):
            continue

        # Handle lines like "HARSHAL CHELIKANI Aspiring Software Engineer" if combined
        cleaned = _clean_candidate_name(txt)
        if not _is_plausible_name(cleaned):
            continue

        words = cleaned.split()
        score = 0.0
        reasons: list[str] = []

        font_ratio = ln.font_size / body_font
        if font_ratio >= 1.35:
            score += 0.42
            reasons.append("font_size_prior")
        elif font_ratio >= 1.12:
            score += 0.22
            reasons.append("font_emphasis")

        if ln.is_bold:
            score += 0.12

        # Position on page (higher y0 and earlier index get moderate boost)
        if idx <= 2:
            score += 0.22
            reasons.append("top_position")
        elif idx <= 6:
            score += 0.10

        if ln.y0 < 160:
            score += 0.12

        # Single-word names (e.g. "Dipanshu", "MANISH") are valid only with strong signal
        if len(words) == 1:
            if font_ratio < 1.25 and idx > 1:
                score -= 0.25

        # Email alignment boost (e.g. imanish.pvt -> manish, dipanshushekhawat -> dipanshu)
        low_clean = cleaned.lower().replace(" ", "")
        if any(tok in low_clean or any(w.lower() in tok for w in words if len(w) >= 4) for tok in email_tokens):
            score += 0.35
            reasons.append("email_alignment")

        # Transformer NER confirmation
        if any(p in cleaned.lower() or any(w.lower() in p for w in words if len(w) >= 4) for p in ner_persons):
            score += 0.28
            reasons.append("bert_ner")

        if score > 0.25:
            scored_candidates.append((min(score, 0.99), cleaned, "+".join(reasons) or "layout_heuristic"))

    if scored_candidates:
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        best_score, best_name, source = scored_candidates[0]
        return best_name, round(best_score, 2), source

    # Filename fallback (strip numeric-only names if email handle exists)
    base = layout.filename.rsplit(".", 1)[0]
    base = re.sub(r"[_\-]+", " ", base)
    base = re.sub(r"\b(resume|cv|final|updated|v\d+)\b", "", base, flags=re.I).strip()
    if base and not base.isdigit() and len(base) >= 2:
        return " ".join(w.capitalize() for w in base.split()), 0.35, "filename_fallback"

    if email_tokens:
        best_tok = max(email_tokens, key=len)
        return best_tok.capitalize(), 0.30, "email_fallback"

    return layout.filename, 0.10, "raw_filename"
