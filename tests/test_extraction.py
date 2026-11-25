from __future__ import annotations

import pytest

from resumeiq.config import PROJECT_ROOT
from resumeiq.eval.ground_truth import SAMPLE_CORPUS_GROUND_TRUTH
from resumeiq.extraction import extract_resume_profile
from resumeiq.extraction.academics import extract_education
from resumeiq.extraction.experience import merge_month_intervals
from resumeiq.extraction.gliner_extractor import normalize_skill_key
from resumeiq.ingestion import parse_document

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_resumes"


def test_interval_union_prevents_double_counting():
    assert merge_month_intervals([(0, 12), (6, 18)]) == 18
    assert merge_month_intervals([(0, 24), (4, 10)]) == 24


def test_academics_ignores_ordinal_semesters_and_averages_sgpa():
    edu_text = (
        "B.Tech CSE AIML\n"
        "1st semester | 8.65 SGPA\n"
        "2nd semester | 9.33 SGPA\n"
        "3rd semester | 8.02 SGPA\n"
        "Class XII 2022 | 95.8%"
    )
    highest, _, gpa, norm = extract_education(edu_text, edu_text)
    assert highest == "Bachelors"
    assert gpa == 8.67
    assert norm == pytest.approx(0.867, abs=0.01)


def test_compound_sections_proof_tiering_and_guided_internships():
    prof_arjun = extract_resume_profile(parse_document(SAMPLE_DIR / "01_arjun_mehta_ml_nlp.txt"), use_ner=False)
    assert "projects" in prof_arjun.sections
    assert "certifications" in prof_arjun.sections
    assert len(prof_arjun.projects) >= 2
    assert prof_arjun.project_depth_score >= 0.75
    assert prof_arjun.recruiter_signals.quantified_impact_score > 0.4
    assert prof_arjun.recruiter_signals.authentic_internship_months >= 6
    assert prof_arjun.recruiter_signals.guided_training_months == 0

    skill_map = {normalize_skill_key(s.canonical_name): s for s in prof_arjun.skills}
    assert "fastapi" in skill_map
    assert skill_map["fastapi"].proven_in_experience_or_projects is True
    assert skill_map["fastapi"].evidence_weight == 1.0

    prof_rohan = extract_resume_profile(parse_document(SAMPLE_DIR / "03_rohan_verma_guided_analyst.txt"), use_ner=False)
    assert prof_rohan.recruiter_signals.guided_training_months == 3
    assert prof_rohan.recruiter_signals.authentic_internship_months == 0
    unproven = [s for s in prof_rohan.skills if not s.proven_in_experience_or_projects]
    assert unproven
    assert all(s.evidence_weight == 0.45 for s in unproven)


def test_open_vocab_mechanical_extraction():
    prof = extract_resume_profile(parse_document(SAMPLE_DIR / "07_meera_iyer_mechanical.txt"), use_ner=False)
    assert prof.recruiter_signals.quantified_impact_score > 0.4
    keys = {normalize_skill_key(s.canonical_name): s for s in prof.skills}
    assert any("solidworks" in k for k in keys)
    assert any("ansys" in k for k in keys)
    assert any(s.proven_in_experience_or_projects for k, s in keys.items() if "solidworks" in k)


def test_sectioner_and_experience_ignore_skillsbuild_prose_tails_and_school_years():
    from resumeiq.extraction.experience import extract_experience_and_projects
    from resumeiq.extraction.sectioner import sections_to_text, segment_sections
    from resumeiq.schemas import DocumentLayout, LayoutLine

    lines = [
        LayoutLine(text="SUMIT", x0=36, y0=33, x1=120, y1=50, font_size=20.0, is_bold=True),
        LayoutLine(text="CAREER OBJECTIVE", x0=36, y0=120, x1=170, y1=132, font_size=12.0, is_bold=True),
        LayoutLine(text="Looking to build real-world", x0=36, y0=140, x1=250, y1=150, font_size=9.0),
        LayoutLine(text="data projects.", x0=36, y0=152, x1=96, y1=162, font_size=9.0),
        LayoutLine(text="WORK EXPERIENCE", x0=36, y0=180, x1=170, y1=192, font_size=12.0, is_bold=True),
        LayoutLine(text="Data Analytics Intern", x0=36, y0=200, x1=170, y1=210, font_size=9.0, is_bold=True),
        LayoutLine(text="IBM SkillsBuild - CSRBOX 06/2024 - 08/2024", x0=36, y0=212, x1=300, y1=222, font_size=9.5),
        LayoutLine(text="• Analyzed accident data in London (2021-2022) with Excel.", x0=36, y0=224, x1=300, y1=234, font_size=9.0),
        LayoutLine(text="EDUCATION", x0=36, y0=260, x1=120, y1=272, font_size=12.0, is_bold=True),
        LayoutLine(text="Class XII (CBSE)", x0=36, y0=280, x1=130, y1=290, font_size=9.0, is_bold=True),
        LayoutLine(text="ABC Sr. Sec. School", x0=36, y0=292, x1=150, y1=302, font_size=9.0),
        LayoutLine(text="2022 - 2023 83%", x0=36, y0=304, x1=200, y1=314, font_size=9.0),
        LayoutLine(text="PROJECTS", x0=328, y0=120, x1=400, y1=132, font_size=12.0, is_bold=True),
        LayoutLine(text="Smart AI Resume Analyzer", x0=328, y0=140, x1=470, y1=150, font_size=9.0, is_bold=True),
        LayoutLine(text="[GitHub Link] [Live Demo]", x0=328, y0=152, x1=450, y1=162, font_size=9.0),
        LayoutLine(text="Python, Streamlit, NLP", x0=328, y0=164, x1=460, y1=174, font_size=9.0),
        LayoutLine(text="• Built ranking pipeline with semantic matching.", x0=328, y0=176, x1=520, y1=186, font_size=9.0),
    ]
    layout = DocumentLayout(
        filename="synthetic.pdf",
        full_text="\n".join(ln.text for ln in lines),
        lines=lines,
        body_font_size=9.0,
        max_font_size=20.0,
    )
    secs = sections_to_text(segment_sections(layout))
    assert "experience" in secs and "projects" in secs
    _, interns, ft_m, intern_m, projs, _, _, sig, _ = extract_experience_and_projects(secs, layout.full_text)
    assert ft_m == 0
    assert intern_m == 3
    assert sig.guided_training_months == 3
    assert len(interns) == 1
    assert len(projs) == 1
    assert projs[0].title == "Smart AI Resume Analyzer"
    assert projs[0].has_live_deployment is True


def test_sample_corpus_extraction_accuracy():
    for fname, gt in SAMPLE_CORPUS_GROUND_TRUTH.items():
        layout = parse_document(SAMPLE_DIR / fname)
        prof = extract_resume_profile(layout, use_ner=False)
        assert prof.candidate_name.lower() == gt.candidate_name.lower(), f"Failed name on {fname}"
        assert prof.contacts.email == gt.email, f"Failed email on {fname}"
        assert prof.highest_education == gt.highest_education
        if gt.university_gpa is not None:
            assert prof.university_gpa == pytest.approx(gt.university_gpa, abs=0.05)
        assert prof.internship_months == gt.internship_months
