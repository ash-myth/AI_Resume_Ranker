from __future__ import annotations

import pytest

from resumeiq.config import PROJECT_ROOT
from resumeiq.extraction import extract_resume_profile
from resumeiq.ingestion import parse_document
from resumeiq.retrieval import analyze_jd, score_bm25
from resumeiq.scoring import rank_candidates

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_resumes"


def test_jd_analyzer_separates_must_have_and_nice_to_have():
    jd = (
        "Looking for an ML Intern.\n"
        "Required: Python, PyTorch, SQL.\n"
        "Nice to have: Docker, Kubernetes."
    )
    spec = analyze_jd(jd)
    assert spec.seniority_tier == "intern_entry"
    assert "Python" in spec.must_have_skills
    assert "PyTorch" in spec.must_have_skills
    assert "Docker" in spec.nice_to_have_skills
    assert len(spec.requirement_clauses) >= 2


def test_hard_negative_resistance_production_ml_outranks_keyword_echo():
    jd = (
        "We are hiring a Data Science & Machine Learning Intern. "
        "Required skills: Python, Pandas, NumPy, Scikit-learn, SQL, Statistics, Probability, "
        "Classification, Regression, EDA, Model Evaluation, Matplotlib, Seaborn, Power BI."
    )
    r_prod = extract_resume_profile(parse_document(SAMPLE_DIR / "01_arjun_mehta_ml_nlp.txt"), use_ner=False)
    r_echo = extract_resume_profile(parse_document(SAMPLE_DIR / "03_rohan_verma_guided_analyst.txt"), use_ner=False)
    r_non = extract_resume_profile(parse_document(SAMPLE_DIR / "06_vikram_nair_non_tech.txt"), use_ner=False)

    bm25_s = score_bm25([r_prod, r_non], jd)
    assert bm25_s[0] > bm25_s[1]

    job_spec = analyze_jd(jd)
    evals, tel = rank_candidates([r_non, r_echo, r_prod], job_spec, use_cross_encoder=True)
    names_ordered = [e.parsed_resume.candidate_name for e in evals]
    assert names_ordered == ["Arjun Mehta", "Rohan Verma", "Vikram Nair"]
    assert evals[0].scores.final_score > evals[1].scores.final_score > evals[2].scores.final_score
    assert sum(evals[0].scores.contributions.values()) == pytest.approx(evals[0].scores.final_score, abs=1e-2)
    assert len(evals[0].requirement_alignments) > 0
    assert tel.total_ms >= 0.0


def test_open_vocab_cross_domain_mechanical_ranking():
    jd = (
        "Hiring a Mechanical Design Intern with hands-on CAD and FEA experience. "
        "Required: SolidWorks, ANSYS Workbench, GD&T, ASME Y14.5, FEA, AutoCAD, DFMEA. "
        "Preferred: CATIA V5, ANSYS Fluent, Six Sigma."
    )
    r_mech = extract_resume_profile(parse_document(SAMPLE_DIR / "07_meera_iyer_mechanical.txt"), use_ner=False)
    r_ml = extract_resume_profile(parse_document(SAMPLE_DIR / "01_arjun_mehta_ml_nlp.txt"), use_ner=False)
    r_web = extract_resume_profile(parse_document(SAMPLE_DIR / "04_kabir_das_fullstack.txt"), use_ner=False)

    job_spec = analyze_jd(jd)
    assert len(job_spec.must_have_skills) >= 3
    evals, _ = rank_candidates([r_ml, r_web, r_mech], job_spec, use_cross_encoder=True)
    assert evals[0].parsed_resume.candidate_name == "Meera Iyer"
    assert evals[0].scores.proof_weighted_must_have > evals[1].scores.proof_weighted_must_have
