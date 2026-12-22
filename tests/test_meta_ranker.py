from __future__ import annotations

import json

import pytest

from resumeiq.config import PROJECT_ROOT
from resumeiq.extraction import extract_resume_profile
from resumeiq.ingestion import parse_document
from resumeiq.retrieval import analyze_jd
from resumeiq.scoring import (
    SENIORITY_WEIGHTS,
    CalibratedMetaRanker,
    MetaRankerArtifact,
    load_meta_ranker,
    rank_candidates,
)

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_resumes"


def test_load_meta_ranker_missing_and_corrupt_fallback(tmp_path):
    assert load_meta_ranker(tmp_path / "does_not_exist.json") is None

    bad = tmp_path / "bad.json"
    bad.write_text("{corrupt json", encoding="utf-8")
    assert load_meta_ranker(bad) is None

    empty_weights = tmp_path / "empty.json"
    empty_weights.write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    assert load_meta_ranker(empty_weights) is None


def test_meta_ranker_artifact_validation_and_additive_contributions():
    artifact = MetaRankerArtifact(
        version="4.0-test",
        trained_on="synthetic",
        cv_metrics={"ndcg@3": 0.91},
        temperature=1.0,
        bias=0.0,
        weights_by_tier={
            "intern_entry": {
                "cross_encoder": 0.5,
                "bi_encoder": 0.3,
                "must_have": 0.2,
                "bm25": -0.1,  # clipped to 0 so contributions stay non-negative
            }
        },
        default_weights={"cross_encoder": 1.0},
        raw_additive=True,
    )
    ranker = CalibratedMetaRanker(artifact)
    feats = {"cross_encoder": 0.8, "bi_encoder": 0.6, "must_have": 0.5, "bm25": 0.9}
    score, contribs = ranker.score(feats, "intern_entry")
    assert 0.0 <= score <= 1.0
    assert all(v >= 0.0 for v in contribs.values())
    assert contribs["bm25"] == 0.0
    assert sum(contribs.values()) == pytest.approx(score, abs=1e-3)

    # Sigmoid temperature calibration mode still rescales contributions to match final_score
    cal_artifact = artifact.model_copy(update={"raw_additive": False, "temperature": 0.5, "bias": -0.4})
    cal_ranker = CalibratedMetaRanker(cal_artifact)
    cal_score, cal_contribs = cal_ranker.score(feats, "intern_entry")
    assert 0.0 <= cal_score <= 1.0
    assert sum(cal_contribs.values()) == pytest.approx(cal_score, abs=2e-3)


def test_rank_candidates_scoring_mode_switch(tmp_path):
    jd = "Looking for an ML Intern. Required: Python, Pandas, Scikit-learn, SQL."
    r1 = extract_resume_profile(parse_document(SAMPLE_DIR / "01_arjun_mehta_ml_nlp.txt"), use_ner=False)
    r2 = extract_resume_profile(parse_document(SAMPLE_DIR / "06_vikram_nair_non_tech.txt"), use_ner=False)
    job_spec = analyze_jd(jd)

    # Missing artifact: auto matches heuristic; calibrated raises FileNotFoundError
    missing_path = tmp_path / "missing_weights.json"
    evals_auto, _ = rank_candidates(
        [r1, r2], job_spec, use_cross_encoder=False, scoring_mode="auto", meta_ranker_path=missing_path
    )
    evals_heur, _ = rank_candidates(
        [r1, r2], job_spec, use_cross_encoder=False, scoring_mode="heuristic", meta_ranker_path=missing_path
    )
    assert [e.scores.final_score for e in evals_auto] == [e.scores.final_score for e in evals_heur]

    with pytest.raises(FileNotFoundError):
        rank_candidates(
            [r1, r2], job_spec, use_cross_encoder=False, scoring_mode="calibrated", meta_ranker_path=missing_path
        )

    # Provide custom artifact weighting education only — should differ from heuristic
    custom_weights_path = tmp_path / "meta_ranker_weights.json"
    custom_payload = {
        "version": "4.0-unit",
        "trained_on": "unit-test",
        "cv_metrics": {"mrr": 1.0},
        "temperature": 1.0,
        "bias": 0.0,
        "weights_by_tier": {
            "intern_entry": {k: (1.0 if k == "must_have" else 0.0) for k in SENIORITY_WEIGHTS["intern_entry"]}
        },
        "default_weights": {"must_have": 1.0},
        "raw_additive": True,
    }
    custom_weights_path.write_text(json.dumps(custom_payload), encoding="utf-8")

    evals_cal, _ = rank_candidates(
        [r1, r2], job_spec, use_cross_encoder=False, scoring_mode="calibrated", meta_ranker_path=custom_weights_path
    )
    evals_auto_loaded, _ = rank_candidates(
        [r1, r2], job_spec, use_cross_encoder=False, scoring_mode="auto", meta_ranker_path=custom_weights_path
    )
    evals_heur_ignored, _ = rank_candidates(
        [r1, r2], job_spec, use_cross_encoder=False, scoring_mode="heuristic", meta_ranker_path=custom_weights_path
    )

    assert [e.scores.final_score for e in evals_cal] == [e.scores.final_score for e in evals_auto_loaded]
    assert evals_cal[0].scores.final_score == pytest.approx(
        evals_cal[0].scores.proof_weighted_must_have, abs=1e-3
    )
    assert evals_cal[0].scores.final_score != evals_heur_ignored[0].scores.final_score
    assert sum(evals_cal[0].scores.contributions.values()) == pytest.approx(
        evals_cal[0].scores.final_score, abs=1e-3
    )
