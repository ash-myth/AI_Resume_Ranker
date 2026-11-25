from __future__ import annotations

import math
import re

import numpy as np
from rank_bm25 import BM25Plus

from resumeiq.schemas import ParsedResume

_STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of", "with",
    "by", "is", "are", "was", "were", "be", "as", "from", "that", "this", "using",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9\+\#\.]{2,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def _build_weighted_doc(resume: ParsedResume) -> list[str]:
    """Build lexical bag emphasizing concrete experience/projects over generic summaries."""
    chunks: list[str] = []
    for sec in ("experience", "internships", "projects"):
        if resume.sections.get(sec):
            chunks.extend([resume.sections[sec]] * 2)

    if resume.sections.get("certifications"):
        chunks.append(resume.sections["certifications"])

    # Only include proven skills twice, listed-only skills once
    proven = " ".join(s.canonical_name for s in resume.skills if s.proven_in_experience_or_projects)
    listed = " ".join(s.canonical_name for s in resume.skills if not s.proven_in_experience_or_projects)
    chunks.extend([proven, proven, listed])
    return _tokenize(" ".join(chunks))


def score_bm25(resumes: list[ParsedResume], jd_text: str) -> np.ndarray:
    """Compute normalized BM25+ scores over proof-weighted resume sections."""
    if not resumes:
        return np.array([], dtype=np.float32)

    corpus = [_build_weighted_doc(r) for r in resumes]
    query = _tokenize(jd_text)
    if not query or all(len(doc) == 0 for doc in corpus):
        return np.zeros(len(resumes), dtype=np.float32)

    bm25 = BM25Plus(corpus)
    n_docs = len(corpus)
    df: dict[str, int] = {}
    for doc in corpus:
        for tok in set(doc):
            df[tok] = df.get(tok, 0) + 1
    bm25.idf = {tok: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5)) for tok, count in df.items()}

    raw = np.asarray(bm25.get_scores(query), dtype=np.float32)
    raw = np.maximum(raw, 0.0)
    max_val = float(raw.max()) if raw.size > 0 else 0.0
    if max_val <= 1e-6:
        return np.zeros(len(resumes), dtype=np.float32)

    denom = max(max_val, float(len(query)) * 0.55)
    return np.clip(raw / denom, 0.0, 1.0)
