from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel

from resumeiq.config import get_settings
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import CandidateEvaluation, JobSpec, RubricCriterion, RubricJudgment

logger = get_logger(__name__)


class LLMProfilePatch(BaseModel):
    candidate_name: str | None = None
    summary_headline: str | None = None
    inferred_skills: list[str] = []


class _RawRubricPayload(BaseModel):
    criteria: list[RubricCriterion] = []
    summary: str = ""


def _build_client(provider: Literal["groq", "nvidia"]):
    from openai import OpenAI

    settings = get_settings()
    if provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not configured in environment.")
        return (
            OpenAI(api_key=settings.groq_api_key, base_url="https://api.groq.com/openai/v1"),
            "llama-3.3-70b-versatile",
        )
    if not settings.nvidia_api_key:
        raise ValueError("NVIDIA_API_KEY is not configured in environment.")
    return (
        OpenAI(api_key=settings.nvidia_api_key, base_url="https://integrate.api.nvidia.com/v1"),
        "meta/llama-3.1-70b-instruct",
    )


def refine_low_confidence_name(
    raw_header: str,
    provider: Literal["groq", "nvidia"] = "groq",
) -> str | None:
    """Fallback structured extraction when layout + NER confidence is below threshold."""
    try:
        client, model = _build_client(provider)
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=150,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Extract the human candidate's full name from the resume header. Return JSON: {\"candidate_name\": \"...\"}. Never return section headers or job titles.",
                },
                {"role": "user", "content": raw_header[:1200]},
            ],
        )
        payload = json.loads(resp.choices[0].message.content or "{}")
        patch = LLMProfilePatch.model_validate(payload)
        return patch.candidate_name
    except Exception as exc:
        logger.warning("LLM name refinement skipped (%s)", exc)
        return None


def _verify_quote_in_text(quote: str, resume_text: str) -> bool:
    if not quote or len(quote.strip()) < 10:
        return False
    norm_q = re.sub(r"\s+", " ", quote.lower()).strip()
    norm_t = re.sub(r"\s+", " ", resume_text.lower())
    if norm_q in norm_t:
        return True
    # Check 5-word sliding token overlap if minor punctuation differs
    q_words = norm_q.split()
    if len(q_words) >= 5:
        for i in range(len(q_words) - 4):
            if " ".join(q_words[i: i + 5]) in norm_t:
                return True
    return False


def evaluate_with_llm_rubric(
    evaluation: CandidateEvaluation,
    job_spec: JobSpec,
    provider: Literal["groq", "nvidia"] = "groq",
) -> RubricJudgment | None:
    """Score candidate on 4 anchored 0-3 recruiter criteria with quote verification."""
    try:
        client, model = _build_client(provider)
        resume = evaluation.parsed_resume
        prompt = (
            f"Target Role ({job_spec.seniority_tier}):\n{job_spec.raw_text[:1200]}\n\n"
            f"Candidate: {resume.candidate_name}\n"
            f"Resume Text:\n{resume.raw_text[:3200]}\n\n"
            "Score this candidate on 4 domain-neutral criteria using an anchored 0-3 scale "
            "(0=absent, 1=listed/basic coursework, 2=solid applied project, 3=production rigor/quantified impact/ownership):\n"
            "1. Technical & Analytical Rigor\n"
            "2. Execution & Delivery Proof\n"
            "3. Experience Authenticity\n"
            "4. Role Requirement Alignment\n"
            "Return strict JSON: {\"criteria\": [{\"criterion\": str, \"score\": int, \"evidence_quote\": str}], \"summary\": str}. "
            "Every evidence_quote MUST be an exact verbatim quote copied from the resume text above."
        )
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=450,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict principal technical recruiter. Penalize unbenchmarked coursework and reward verified metrics, CI/deployment, and production internships.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        raw_obj = json.loads(resp.choices[0].message.content or "{}")
        parsed = _RawRubricPayload.model_validate(raw_obj)
        verified_criteria: list[RubricCriterion] = []
        total_pts = 0.0
        for c in parsed.criteria[:4]:
            clamped_score = max(0, min(3, int(c.score)))
            is_verified = _verify_quote_in_text(c.evidence_quote, resume.raw_text)
            # Penalize ungrounded LLM claims lacking a verifiable quote
            effective_score = clamped_score if (is_verified or clamped_score == 0) else max(0, clamped_score - 1)
            total_pts += effective_score
            verified_criteria.append(
                RubricCriterion(
                    criterion=c.criterion,
                    score=effective_score,
                    evidence_quote=c.evidence_quote,
                    verified_in_resume=is_verified,
                )
            )
        overall = round(total_pts / max(1, len(verified_criteria) * 3), 4) if verified_criteria else 0.0
        return RubricJudgment(criteria=verified_criteria, summary=parsed.summary.strip(), overall_rubric_score=overall)
    except Exception as exc:
        logger.warning("LLM-Rubric judgment failed (%s)", exc)
        return None
