from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import numpy as np

from resumeiq.config import get_settings
from resumeiq.extraction.gliner_extractor import normalize_skill_key
from resumeiq.extraction.llm_refiner import evaluate_with_llm_rubric
from resumeiq.logging_utils import get_logger
from resumeiq.retrieval.bi_encoder import SectionBiEncoder
from resumeiq.retrieval.bm25 import score_bm25
from resumeiq.retrieval.cross_encoder import NeuralReranker
from resumeiq.schemas import (
    CandidateEvaluation,
    JobSpec,
    ParsedResume,
    ScoreBreakdown,
    SeniorityTier,
    TelemetrySnapshot,
)
from resumeiq.scoring.meta_ranker import CalibratedMetaRanker, load_meta_ranker

logger = get_logger(__name__)

# Uniform, domain-agnostic scoring weights calibrated purely by target seniority tier
SENIORITY_WEIGHTS: dict[SeniorityTier, dict[str, float]] = {
    "intern_entry": {
        "cross_encoder": 0.28,
        "bi_encoder": 0.18,
        "bm25": 0.05,
        "must_have": 0.24,
        "nice_to_have": 0.04,
        "quantified_impact": 0.08,
        "project_depth": 0.06,
        "experience": 0.04,
        "academic": 0.02,
        "education": 0.01,
    },
    "mid_level": {
        "cross_encoder": 0.28,
        "bi_encoder": 0.16,
        "bm25": 0.05,
        "must_have": 0.22,
        "nice_to_have": 0.04,
        "quantified_impact": 0.07,
        "project_depth": 0.04,
        "experience": 0.11,
        "academic": 0.01,
        "education": 0.02,
    },
    "senior_lead": {
        "cross_encoder": 0.28,
        "bi_encoder": 0.14,
        "bm25": 0.04,
        "must_have": 0.20,
        "nice_to_have": 0.04,
        "quantified_impact": 0.07,
        "project_depth": 0.03,
        "experience": 0.17,
        "academic": 0.01,
        "education": 0.02,
    },
}

_EDU_SCORES = {"PhD": 1.0, "Masters": 0.85, "Bachelors": 0.70, "Diploma": 0.50, "Other": 0.35}


def _ranks_from_scores(scores: np.ndarray) -> list[int]:
    order = np.argsort(-scores)
    ranks = [0] * len(scores)
    for rank_idx, cand_idx in enumerate(order, start=1):
        ranks[int(cand_idx)] = rank_idx
    return ranks


def _fit_tier(score: float) -> Literal["Strong Match", "Qualified", "Partial Match", "Weak Match"]:
    if score >= 0.70:
        return "Strong Match"
    if score >= 0.54:
        return "Qualified"
    if score >= 0.38:
        return "Partial Match"
    return "Weak Match"


def _extract_evidence_snippets(resume: ParsedResume, matched_skills: list[str]) -> list[str]:
    if not matched_skills:
        return []
    targets = {normalize_skill_key(s) for s in matched_skills[:12]}
    snippets: list[str] = []
    for b in resume.evidence_bullets:
        if b.section == "summary":
            continue
        low = normalize_skill_key(b.text)
        if any(t in low for t in targets):
            snippets.append(f"[{b.section}] {b.text}")
        if len(snippets) >= 5:
            break
    return snippets


def _gpu_telemetry(device: str) -> tuple[str | None, float, float]:
    if device != "cuda":
        return None, 0.0, 0.0
    try:
        import torch

        name = torch.cuda.get_device_name(0)
        alloc = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        peak = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        return name, alloc, peak
    except Exception:
        return None, 0.0, 0.0


def rank_candidates(
    resumes: list[ParsedResume],
    job_spec: JobSpec,
    use_cross_encoder: bool = True,
    cross_encoder_model: str | None = None,
    weight_override: dict[str, float] | None = None,
    scoring_mode: Literal["auto", "heuristic", "calibrated"] = "auto",
    meta_ranker_path: Path | str | None = None,
    llm_provider: Literal["groq", "nvidia"] | None = None,
    top_k_llm_critique: int = 3,
    ingestion_ms: float = 0.0,
    extraction_ms: float = 0.0,
) -> tuple[list[CandidateEvaluation], TelemetrySnapshot]:
    """Execute domain-agnostic hybrid retrieval, multi-passage reranking, and universal scoring."""
    settings = get_settings()
    device = settings.resolve_device()
    t0 = time.perf_counter()

    if not resumes:
        return [], TelemetrySnapshot(device=device)

    logger.info(
        "[JD] tier=%s | must_have=%d | nice_to_have=%d | clauses=%d",
        job_spec.seniority_tier,
        len(job_spec.must_have_skills),
        len(job_spec.nice_to_have_skills),
        len(job_spec.requirement_clauses),
    )

    t_ret0 = time.perf_counter()
    bm25_scores = score_bm25(resumes, job_spec.raw_text)
    bi_encoder = SectionBiEncoder(device=device)
    bi_scores, cand_alignments = bi_encoder.score_with_alignments(
        resumes, job_spec.requirement_clauses or [job_spec.raw_text]
    )
    retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
    logger.info(
        "[RETRIEVE] Stage-1 BM25+ & Bullet MaxSim (%s) across %d candidate(s) (%.0f ms)",
        bi_encoder.model_name,
        len(resumes),
        retrieval_ms,
    )

    bm25_ranks = _ranks_from_scores(bm25_scores)
    bi_ranks = _ranks_from_scores(bi_scores)
    rrf_k = settings.rrf_k
    max_rrf = 2.0 / (rrf_k + 1)
    rrf_scores = np.asarray(
        [((1.0 / (rrf_k + r_b)) + (1.0 / (rrf_k + r_d))) / max_rrf for r_b, r_d in zip(bm25_ranks, bi_ranks, strict=True)],
        dtype=np.float32,
    )

    t_rerank0 = time.perf_counter()
    ce_model_name = cross_encoder_model or settings.resolve_cross_encoder(device)
    if use_cross_encoder:
        reranker = NeuralReranker(model_name=ce_model_name, device=device)
        ce_scores = reranker.rerank(resumes, job_spec.raw_text, must_have_skills=job_spec.must_have_skills)
    else:
        ce_scores = bi_scores.copy()
        ce_model_name = "disabled"
    rerank_ms = (time.perf_counter() - t_rerank0) * 1000.0
    logger.info("[RERANK] Stage-2 Cross-Encoder (%s) (%.0f ms)", ce_model_name, rerank_ms)
    ce_ranks = _ranks_from_scores(ce_scores)

    meta_ranker: CalibratedMetaRanker | None = None
    if weight_override is None:
        if scoring_mode == "calibrated":
            meta_ranker = load_meta_ranker(meta_ranker_path)
            if meta_ranker is None:
                raise FileNotFoundError(
                    "scoring_mode='calibrated' requested but meta-ranker weights artifact was missing or invalid."
                )
        elif scoring_mode == "auto":
            meta_ranker = load_meta_ranker(meta_ranker_path)

    if meta_ranker is not None:
        w = meta_ranker.weights_for_tier(job_spec.seniority_tier)
        logger.info("[SCORE] Using CalibratedMetaRanker (version=%s)", meta_ranker.artifact.version)
    else:
        base_weights = dict(weight_override or SENIORITY_WEIGHTS[job_spec.seniority_tier])
        total_w = sum(base_weights.values())
        w = {k: v / max(total_w, 1e-6) for k, v in base_weights.items()}
    exp_cap_yrs = {"intern_entry": 1.0, "mid_level": 4.0, "senior_lead": 7.0}[job_spec.seniority_tier]

    evaluations: list[CandidateEvaluation] = []
    for i, r in enumerate(resumes):
        substantive_text = "\n".join(
            r.sections.get(s, "") for s in ("experience", "internships", "projects", "certifications") if r.sections.get(s)
        )
        matched_must, proven_must, listed_only_must, missing_must, proof_weighted_must = (
            bi_encoder.match_skills_semantically(job_spec.must_have_skills, r.skills, substantive_text)
        )
        matched_nice, _, _, missing_nice, nice_cov = bi_encoder.match_skills_semantically(
            job_spec.nice_to_have_skills, r.skills, substantive_text
        )

        must_cov = len(matched_must) / len(job_spec.must_have_skills) if job_spec.must_have_skills else 1.0
        sig = r.recruiter_signals
        intern_prod_wt = 0.90 if job_spec.seniority_tier == "intern_entry" else 0.55
        intern_guided_wt = 0.30 if job_spec.seniority_tier == "intern_entry" else 0.15
        effective_yrs = (
            r.full_time_months
            + intern_prod_wt * sig.authentic_internship_months
            + intern_guided_wt * sig.guided_training_months
        ) / 12.0
        exp_score = min(effective_yrs / exp_cap_yrs, 1.0)

        edu_score = _EDU_SCORES.get(r.highest_education, 0.35)
        acad_score = r.normalized_gpa if r.normalized_gpa is not None else 0.72

        features = {
            "cross_encoder": float(ce_scores[i]),
            "bi_encoder": float(bi_scores[i]),
            "bm25": float(bm25_scores[i]),
            "must_have": float(proof_weighted_must),
            "nice_to_have": float(nice_cov),
            "quantified_impact": float(sig.quantified_impact_score),
            "project_depth": float(r.project_depth_score),
            "experience": float(exp_score),
            "academic": float(acad_score),
            "education": float(edu_score),
        }
        if meta_ranker is not None:
            final_score, contributions = meta_ranker.score(features, job_spec.seniority_tier)
        else:
            contributions = {k: round(w.get(k, 0.0) * val, 4) for k, val in features.items()}
            final_score = round(min(max(sum(contributions.values()), 0.0), 1.0), 4)

        breakdown = ScoreBreakdown(
            bm25_score=round(float(bm25_scores[i]), 4),
            bi_encoder_sim=round(float(bi_scores[i]), 4),
            cross_encoder_score=round(float(ce_scores[i]), 4),
            rrf_score=round(float(rrf_scores[i]), 4),
            must_have_coverage=round(must_cov, 4),
            proof_weighted_must_have=round(proof_weighted_must, 4),
            nice_to_have_coverage=round(nice_cov, 4),
            quantified_impact_score=round(sig.quantified_impact_score, 4),
            evidence_ratio_score=round(sig.evidence_bullet_ratio, 4),
            experience_score=round(exp_score, 4),
            project_depth_score=round(r.project_depth_score, 4),
            education_score=round(edu_score, 4),
            academic_score=round(acad_score, 4),
            recency_score=round(r.recency_score, 4),
            final_score=final_score,
            bm25_rank=bm25_ranks[i],
            bi_encoder_rank=bi_ranks[i],
            cross_encoder_rank=ce_ranks[i],
            contributions=contributions,
        )

        evaluations.append(
            CandidateEvaluation(
                rank=0,
                fit_tier=_fit_tier(final_score),
                parsed_resume=r,
                scores=breakdown,
                matched_must_have=matched_must,
                proven_must_have=proven_must,
                listed_only_must_have=listed_only_must,
                matched_nice_to_have=matched_nice,
                missing_must_have=missing_must,
                missing_nice_to_have=missing_nice,
                requirement_alignments=cand_alignments[i],
                evidence_snippets=_extract_evidence_snippets(r, matched_must + matched_nice),
            )
        )

    evaluations.sort(key=lambda e: e.scores.final_score, reverse=True)
    for rank_idx, ev in enumerate(evaluations, start=1):
        ev.rank = rank_idx
        logger.info(
            "[RANK] #%d %s (%s) | final=%.1f%% ce=%.1f%% maxsim=%.1f%% skills=%d/%d (proven=%d)",
            rank_idx,
            ev.parsed_resume.candidate_name,
            ev.parsed_resume.candidate_id,
            ev.scores.final_score * 100,
            ev.scores.cross_encoder_score * 100,
            ev.scores.bi_encoder_sim * 100,
            len(ev.matched_must_have),
            len(job_spec.must_have_skills),
            len(ev.proven_must_have),
        )
        if llm_provider and rank_idx <= top_k_llm_critique:
            logger.info("[RUBRIC] Evaluating #%d %s via %s", rank_idx, ev.parsed_resume.candidate_name, llm_provider)
            judgment = evaluate_with_llm_rubric(ev, job_spec, provider=llm_provider)
            if judgment:
                ev.rubric_judgment = judgment
                ev.llm_critique = judgment.summary

    gpu_name, vram_alloc, vram_peak = _gpu_telemetry(device)
    total_ms = (time.perf_counter() - t0) * 1000.0
    telemetry = TelemetrySnapshot(
        device=device,
        gpu_name=gpu_name,
        vram_allocated_mb=vram_alloc,
        vram_peak_mb=vram_peak,
        bi_encoder_model=bi_encoder.model_name,
        cross_encoder_model=ce_model_name,
        ingestion_ms=round(ingestion_ms, 1),
        extraction_ms=round(extraction_ms, 1),
        retrieval_ms=round(retrieval_ms, 1),
        rerank_ms=round(rerank_ms, 1),
        total_ms=round(total_ms + ingestion_ms + extraction_ms, 1),
    )
    return evaluations, telemetry
