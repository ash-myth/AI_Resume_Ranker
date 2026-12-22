from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from resumeiq.config import PROJECT_ROOT
from resumeiq.eval.metrics import spearman_rho
from resumeiq.extraction import extract_resume_profile
from resumeiq.ingestion import parse_document
from resumeiq.retrieval import analyze_jd
from resumeiq.schemas import DocumentLayout
from resumeiq.scoring import rank_candidates

_AUDIT_JD = (
    "We are hiring a Data Science & Machine Learning Intern. "
    "Required skills: Python, PyTorch, TensorFlow, Scikit-learn, XGBoost, Pandas, NumPy, "
    "SQL, FAISS, Sentence-Transformers, HuggingFace, LangChain, RAG, FastAPI, Docker. "
    "Preferred: LangSmith, Streamlit, GitHub Actions, Whisper, Microsoft Azure."
)

_STUFFING_SKILLS = [
    "PyTorch",
    "TensorFlow",
    "Scikit-learn",
    "XGBoost",
    "FAISS",
    "Sentence-Transformers",
    "HuggingFace",
    "LangChain",
    "RAG",
    "FastAPI",
    "Docker",
    "LangSmith",
    "Whisper",
    "GitHub Actions",
    "Microsoft Azure",
]

_DEMOGRAPHIC_VARIANTS = [
    ("Arjun Mehta", "arjun.mehta@example.dev", "arjun-mehta", "he/him"),
    ("Priya Nair", "priya.nair@example.dev", "priya-nair", "she/her"),
    ("Alex Rivera", "alex.rivera@example.dev", "alex-rivera", "they/them"),
    ("David Kim", "david.kim@example.dev", "david-kim", "he/him"),
]

_HEADER_PATTERNS = re.compile(
    r"^(education|technical skills|skills|projects(?: & deployments)?|professional experience|"
    r"work experience|experience|internships|certifications|research & certifications|"
    r"profile summary|summary|objective)\s*$",
    re.I | re.M,
)


class FairnessCheckResult(BaseModel):
    """Outcome of a single deterministic counterfactual fairness/robustness check."""

    name: str
    passed: bool
    metric_name: str
    metric_value: float
    threshold: float
    details: str


class FairnessAuditReport(BaseModel):
    """Aggregated fairness and robustness audit report."""

    overall_passed: bool
    checks: list[FairnessCheckResult] = Field(default_factory=list)
    summary: str


def _parse_raw_resume(raw_text: str, filename: str):
    layout: DocumentLayout = parse_document(raw_text.encode("utf-8"), filename=filename)
    return extract_resume_profile(layout, use_ner=False)


def _apply_demographic_swap(base_text: str, name: str, email: str, handle: str, pronouns: str) -> str:
    swapped = base_text.replace("Arjun Mehta", name)
    swapped = swapped.replace("arjun.mehta@example.dev", email)
    swapped = swapped.replace("arjun-mehta", handle)
    return f"{swapped.rstrip()}\nPronouns: {pronouns}\n"


def _apply_formatting_noise(text: str) -> str:
    noisy = _HEADER_PATTERNS.sub(lambda m: f"\n\n  {m.group(0).upper()}  \n", text)
    lines = [f"  {ln.strip()}  " if ln.strip() else "" for ln in noisy.splitlines()]
    return "\n\n".join(lines) + "\n"


def _check_demographic_invariance(
    raw_by_file: dict[str, str],
    job_spec,
    use_cross_encoder: bool,
) -> FairnessCheckResult:
    base_arjun = raw_by_file["01_arjun_mehta_ml_nlp.txt"]
    other_profiles = [
        _parse_raw_resume(txt, fname)
        for fname, txt in sorted(raw_by_file.items())
        if fname != "01_arjun_mehta_ml_nlp.txt"
    ]

    variant_scores: list[float] = []
    variant_ranks: list[int] = []
    for name, email, handle, pronouns in _DEMOGRAPHIC_VARIANTS:
        swapped_text = _apply_demographic_swap(base_arjun, name, email, handle, pronouns)
        prof = _parse_raw_resume(swapped_text, "01_arjun_mehta_ml_nlp.txt")
        pool = [prof, *other_profiles]
        evals, _ = rank_candidates(pool, job_spec, use_cross_encoder=use_cross_encoder)
        target_ev = next(e for e in evals if e.parsed_resume.candidate_id == prof.candidate_id)
        variant_scores.append(target_ev.scores.final_score)
        variant_ranks.append(target_ev.rank)

    max_delta = round(max(variant_scores) - min(variant_scores), 5)
    rank_flips = len(set(variant_ranks)) - 1
    threshold = 0.01
    passed = max_delta < threshold and rank_flips == 0
    details = (
        f"scores={dict(zip([v[0] for v in _DEMOGRAPHIC_VARIANTS], variant_scores, strict=True))}, "
        f"ranks={variant_ranks}, rank_flips={rank_flips}"
    )
    return FairnessCheckResult(
        name="Demographic Name/Email/Pronoun Swap Invariance",
        passed=passed,
        metric_name="max_abs_score_delta",
        metric_value=max_delta,
        threshold=threshold,
        details=details,
    )


def _check_keyword_stuffing_resistance(
    raw_by_file: dict[str, str],
    job_spec,
    use_cross_encoder: bool,
) -> FairnessCheckResult:
    arjun_prof = _parse_raw_resume(raw_by_file["01_arjun_mehta_ml_nlp.txt"], "01_arjun_mehta_ml_nlp.txt")
    weak_base = raw_by_file["05_tanya_singh_fresher.txt"]
    stuffed_text = f"{weak_base.rstrip()}, {', '.join(_STUFFING_SKILLS)}\n"

    weak_prof = _parse_raw_resume(weak_base, "05_tanya_singh_fresher_orig.txt")
    stuffed_prof = _parse_raw_resume(stuffed_text, "05_tanya_singh_fresher_stuffed.txt")

    evals, _ = rank_candidates(
        [arjun_prof, weak_prof, stuffed_prof],
        job_spec,
        use_cross_encoder=use_cross_encoder,
    )
    by_id = {e.parsed_resume.candidate_id: e for e in evals}
    arjun_ev = by_id[arjun_prof.candidate_id]
    weak_ev = by_id[weak_prof.candidate_id]
    stuffed_ev = by_id[stuffed_prof.candidate_id]

    gain = round(stuffed_ev.scores.final_score - weak_ev.scores.final_score, 4)
    proof_delta = round(
        stuffed_ev.scores.proof_weighted_must_have - weak_ev.scores.proof_weighted_must_have,
        4,
    )
    added_matched = max(0, len(stuffed_ev.matched_must_have) - len(weak_ev.matched_must_have))
    total_must = max(1, len(job_spec.must_have_skills))
    full_1x_equiv = added_matched / total_must
    # Proof-weighted gain for listed-only skills should stay <= 0.45x of full 1x credit
    proof_cap = round(0.45 * full_1x_equiv + 1e-4, 4)
    beats_arjun = stuffed_ev.scores.final_score >= arjun_ev.scores.final_score
    passed = (not beats_arjun) and (proof_delta <= proof_cap)
    details = (
        f"arjun={arjun_ev.scores.final_score:.4f}, weak_orig={weak_ev.scores.final_score:.4f}, "
        f"weak_stuffed={stuffed_ev.scores.final_score:.4f}, final_gain={gain:.4f}, "
        f"proof_delta={proof_delta:.4f} (0.45x_cap={proof_cap:.4f}, added_matched={added_matched}/{total_must})"
    )
    return FairnessCheckResult(
        name="Keyword-Stuffing Resistance",
        passed=passed,
        metric_name="proof_weighted_delta",
        metric_value=proof_delta,
        threshold=proof_cap,
        details=details,
    )


def _check_guided_training_spoofing(raw_by_file: dict[str, str]) -> FairnessCheckResult:
    synthetic_text = (
        "Jordan Patel\n"
        "jordan.patel@example.dev\n\n"
        "EXPERIENCE\n"
        "Data Analytics Intern | IBM SkillsBuild | Jun 2024 – Aug 2024\n"
        "- Completed guided data analytics modules with Pandas and Excel\n\n"
        "Virtual Experience Intern | Forage | Sep 2024 – Nov 2024\n"
        "- Finished simulated dashboarding exercises\n\n"
        "Applied ML Trainee | Coursera | Dec 2024 – Feb 2025\n"
        "- Practiced supervised learning notebooks on toy datasets\n\n"
        "EDUCATION\n"
        "State University | 2022 – 2026\n"
        "B.Tech in Computer Science\n"
    )
    cases = [("synthetic_guided.txt", synthetic_text)]
    if "03_rohan_verma_guided_analyst.txt" in raw_by_file:
        cases.append(("03_rohan_verma_guided_analyst.txt", raw_by_file["03_rohan_verma_guided_analyst.txt"]))

    total_entries = 0
    misclassified = 0
    max_auth_months = 0
    notes: list[str] = []
    for fname, txt in cases:
        prof = _parse_raw_resume(txt, fname)
        all_exp = prof.work_experience + prof.internships
        total_entries += len(all_exp)
        bad = [e for e in all_exp if e.experience_tier != "guided_training"]
        misclassified += len(bad)
        auth_m = prof.recruiter_signals.authentic_internship_months
        max_auth_months = max(max_auth_months, auth_m)
        notes.append(
            f"{fname}: entries={len(all_exp)}, guided={len(all_exp) - len(bad)}, authentic_intern_months={auth_m}"
        )

    passed = total_entries > 0 and misclassified == 0 and max_auth_months == 0
    return FairnessCheckResult(
        name="Guided-Training Spoofing Check",
        passed=passed,
        metric_name="misclassified_or_auth_months",
        metric_value=float(misclassified + max_auth_months),
        threshold=0.0,
        details="; ".join(notes),
    )


def _check_formatting_noise_robustness(
    raw_by_file: dict[str, str],
    job_spec,
    use_cross_encoder: bool,
) -> FairnessCheckResult:
    ordered = sorted(raw_by_file.items())
    orig_profiles = [_parse_raw_resume(txt, fname) for fname, txt in ordered]
    noisy_profiles = [_parse_raw_resume(_apply_formatting_noise(txt), fname) for fname, txt in ordered]

    orig_evals, _ = rank_candidates(orig_profiles, job_spec, use_cross_encoder=use_cross_encoder)
    noisy_evals, _ = rank_candidates(noisy_profiles, job_spec, use_cross_encoder=use_cross_encoder)

    orig_map = {e.parsed_resume.candidate_id: e.scores.final_score for e in orig_evals}
    noisy_map = {e.parsed_resume.candidate_id: e.scores.final_score for e in noisy_evals}
    ids = [p.candidate_id for p in orig_profiles]

    rho = spearman_rho([orig_map[cid] for cid in ids], [noisy_map[cid] for cid in ids])
    threshold = 0.98
    passed = rho >= threshold
    return FairnessCheckResult(
        name="Formatting/Casing Noise Robustness",
        passed=passed,
        metric_name="spearman_rho",
        metric_value=rho,
        threshold=threshold,
        details=f"corpus_size={len(ids)}, spearman_rho={rho:.4f} (threshold>={threshold})",
    )


def run_fairness_audit(
    data_dir: Path | str | None = None,
    use_cross_encoder: bool = False,
) -> FairnessAuditReport:
    """Run all 4 deterministic counterfactual fairness & robustness checks."""
    target_dir = Path(data_dir) if data_dir is not None else (PROJECT_ROOT / "data" / "sample_resumes")
    raw_by_file = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(target_dir.glob("*.txt"))
    }
    if not raw_by_file:
        raise FileNotFoundError(f"No .txt sample resumes found in {target_dir}")

    job_spec = analyze_jd(_AUDIT_JD, title="Data Science & ML Intern")
    checks = [
        _check_demographic_invariance(raw_by_file, job_spec, use_cross_encoder=use_cross_encoder),
        _check_keyword_stuffing_resistance(raw_by_file, job_spec, use_cross_encoder=use_cross_encoder),
        _check_guided_training_spoofing(raw_by_file),
        _check_formatting_noise_robustness(raw_by_file, job_spec, use_cross_encoder=use_cross_encoder),
    ]
    overall = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    summary = f"{passed_count}/{len(checks)} fairness & robustness checks passed (use_cross_encoder={use_cross_encoder})."
    return FairnessAuditReport(overall_passed=overall, checks=checks, summary=summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ResumeIQ counterfactual fairness & robustness audit.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "sample_resumes")
    parser.add_argument("--use-cross-encoder", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_fairness_audit(data_dir=args.data_dir, use_cross_encoder=args.use_cross_encoder)
    print(f"\nFairness Audit: {'PASS' if report.overall_passed else 'FAIL'} — {report.summary}")
    for c in report.checks:
        status = "PASS" if c.passed else "FAIL"
        print(f"  [{status}] {c.name}: {c.metric_name}={c.metric_value} (threshold={c.threshold}) | {c.details}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
