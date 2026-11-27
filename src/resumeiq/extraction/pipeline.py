from __future__ import annotations

import time
from typing import Literal

from resumeiq.extraction.academics import extract_education
from resumeiq.extraction.experience import extract_experience_and_projects
from resumeiq.extraction.gliner_extractor import extract_skills_open_vocab
from resumeiq.extraction.llm_refiner import refine_low_confidence_name
from resumeiq.extraction.ner_extractor import extract_candidate_name, extract_contacts
from resumeiq.extraction.sectioner import sections_to_text, segment_sections
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import DocumentLayout, ParsedResume

logger = get_logger(__name__)


def extract_resume_profile(
    layout: DocumentLayout,
    use_ner: bool = True,
    llm_provider: Literal["groq", "nvidia"] | None = None,
) -> ParsedResume:
    """Run domain-agnostic hybrid extraction over a spatially parsed DocumentLayout."""
    t0 = time.perf_counter()
    section_lines = segment_sections(layout)
    sections = sections_to_text(section_lines)
    contacts = extract_contacts(layout)
    name, name_conf, name_src = extract_candidate_name(layout, contacts, use_ner=use_ner)

    if llm_provider and name_conf < 0.50:
        header_excerpt = "\n".join(ln.text for ln in layout.lines[:20])
        refined = refine_low_confidence_name(header_excerpt, provider=llm_provider)
        if refined and len(refined.split()) <= 4:
            name = refined
            name_conf = 0.88
            name_src = f"llm_{llm_provider}"

    edu_text = sections.get("education", "")
    highest_edu, edu_entries, uni_gpa, norm_gpa = extract_education(edu_text, layout.full_text)

    (
        work_entries,
        intern_entries,
        ft_months,
        intern_months,
        projects,
        proj_depth,
        evidence_bullets,
        recruiter_signals,
        recency,
    ) = extract_experience_and_projects(sections, layout.full_text)

    skills = extract_skills_open_vocab(sections, layout.full_text)
    certs = [s.canonical_name for s in skills if s.category == "certification"]
    total_yrs = round((ft_months + intern_months) / 12.0, 2)
    proven_cnt = sum(1 for s in skills if s.proven_in_experience_or_projects)
    logger.info(
        "[EXTRACT] %s -> name=%r (src=%s, conf=%.2f) | sections=%s | skills=%d (%d proven) | exp=%dm FT / %dm intern | projects=%d | gpa=%s (%.0f ms)",
        layout.filename,
        name,
        name_src,
        name_conf,
        list(sections.keys()),
        len(skills),
        proven_cnt,
        ft_months,
        intern_months,
        len(projects),
        uni_gpa if uni_gpa is not None else "N/A",
        (time.perf_counter() - t0) * 1000.0,
    )

    return ParsedResume(
        candidate_id=layout.filename,
        candidate_name=name,
        name_confidence=name_conf,
        name_source=name_src,
        contacts=contacts,
        sections=sections,
        highest_education=highest_edu,  # type: ignore[arg-type]
        education_entries=edu_entries,
        university_gpa=uni_gpa,
        normalized_gpa=norm_gpa,
        work_experience=work_entries,
        internships=intern_entries,
        full_time_months=ft_months,
        internship_months=intern_months,
        total_experience_years=total_yrs,
        projects=projects,
        project_depth_score=proj_depth,
        evidence_bullets=evidence_bullets,
        recruiter_signals=recruiter_signals,
        certifications=certs,
        skills=skills,
        recency_score=recency,
        raw_text=layout.full_text,
        ingestion_source=layout.extraction_method,
        parse_warnings=layout.warnings,
    )
