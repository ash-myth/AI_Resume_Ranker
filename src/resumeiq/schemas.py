from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TextSpan(BaseModel):
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float
    is_bold: bool = False
    page_num: int = 0


class LayoutLine(BaseModel):
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float
    is_bold: bool = False
    page_num: int = 0
    column_idx: int = 0


class DocumentLayout(BaseModel):
    filename: str
    full_text: str
    lines: list[LayoutLine] = Field(default_factory=list)
    body_font_size: float = 10.0
    max_font_size: float = 10.0
    page_count: int = 1
    is_multi_column: bool = False
    extraction_method: str = "deterministic"
    warnings: list[str] = Field(default_factory=list)


class ContactInfo(BaseModel):
    email: str | None = None
    phone: str | None = None
    linkedin: str | None = None
    github: str | None = None
    leetcode: str | None = None
    kaggle: str | None = None
    portfolio: str | None = None


class EducationEntry(BaseModel):
    degree_level: Literal["PhD", "Masters", "Bachelors", "Diploma", "Secondary", "Other"] = "Other"
    institution: str | None = None
    field_of_study: str | None = None
    gpa: float | None = None
    gpa_scale: float | None = None
    normalized_gpa: float | None = None
    start_year: int | None = None
    end_year: int | None = None


class ExperienceEntry(BaseModel):
    title: str = ""
    organization: str = ""
    is_internship: bool = False
    experience_tier: Literal["production", "guided_training"] = "production"
    start_ym: str | None = None
    end_ym: str | None = None
    duration_months: int = 0
    highlights: list[str] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    title: str
    tech_stack: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)
    has_quantified_impact: bool = False
    has_live_deployment: bool = False


class EvidenceBullet(BaseModel):
    text: str
    section: str
    weight: float = 1.0
    has_metric: bool = False


class RecruiterSignals(BaseModel):
    quantified_impact_score: float = 0.0
    evidence_bullet_ratio: float = 0.0
    authentic_internship_months: int = 0
    guided_training_months: int = 0
    substantive_bullets_count: int = 0


class SkillMatch(BaseModel):
    canonical_name: str
    category: Literal["technical_skill", "tool_or_software", "methodology", "certification"] = "technical_skill"
    confidence: float = 1.0
    evidence_section: str = "general"
    proven_in_experience_or_projects: bool = False
    evidence_weight: float = 0.45


class ParsedResume(BaseModel):
    candidate_id: str
    candidate_name: str
    name_confidence: float = 0.0
    name_source: str = "unknown"
    contacts: ContactInfo = Field(default_factory=ContactInfo)
    sections: dict[str, str] = Field(default_factory=dict)
    highest_education: Literal["PhD", "Masters", "Bachelors", "Diploma", "Other"] = "Other"
    education_entries: list[EducationEntry] = Field(default_factory=list)
    university_gpa: float | None = None
    normalized_gpa: float | None = None
    work_experience: list[ExperienceEntry] = Field(default_factory=list)
    internships: list[ExperienceEntry] = Field(default_factory=list)
    full_time_months: int = 0
    internship_months: int = 0
    total_experience_years: float = 0.0
    projects: list[ProjectEntry] = Field(default_factory=list)
    project_depth_score: float = 0.0
    evidence_bullets: list[EvidenceBullet] = Field(default_factory=list)
    recruiter_signals: RecruiterSignals = Field(default_factory=RecruiterSignals)
    certifications: list[str] = Field(default_factory=list)
    skills: list[SkillMatch] = Field(default_factory=list)
    recency_score: float = 0.7
    raw_text: str = ""
    ingestion_source: str = "deterministic"
    parse_warnings: list[str] = Field(default_factory=list)


SeniorityTier = Literal["intern_entry", "mid_level", "senior_lead"]


class JobSpec(BaseModel):
    title: str = "Target Role"
    seniority_tier: SeniorityTier = "intern_entry"
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    requirement_clauses: list[str] = Field(default_factory=list)
    min_years_experience: float = 0.0
    raw_text: str


class RequirementAlignment(BaseModel):
    requirement: str
    matched_bullet: str
    section: str
    similarity: float


class RubricCriterion(BaseModel):
    criterion: str
    score: int
    evidence_quote: str = ""
    verified_in_resume: bool = False


class RubricJudgment(BaseModel):
    criteria: list[RubricCriterion] = Field(default_factory=list)
    summary: str = ""
    overall_rubric_score: float = 0.0


class ScoreBreakdown(BaseModel):
    bm25_score: float = 0.0
    bi_encoder_sim: float = 0.0
    cross_encoder_score: float = 0.0
    rrf_score: float = 0.0
    must_have_coverage: float = 0.0
    proof_weighted_must_have: float = 0.0
    nice_to_have_coverage: float = 0.0
    quantified_impact_score: float = 0.0
    evidence_ratio_score: float = 0.0
    experience_score: float = 0.0
    project_depth_score: float = 0.0
    education_score: float = 0.0
    academic_score: float = 0.0
    recency_score: float = 0.0
    final_score: float = 0.0
    bm25_rank: int = 0
    bi_encoder_rank: int = 0
    cross_encoder_rank: int = 0
    contributions: dict[str, float] = Field(default_factory=dict)


class CandidateEvaluation(BaseModel):
    rank: int
    fit_tier: Literal["Strong Match", "Qualified", "Partial Match", "Weak Match"]
    parsed_resume: ParsedResume
    scores: ScoreBreakdown
    matched_must_have: list[str] = Field(default_factory=list)
    proven_must_have: list[str] = Field(default_factory=list)
    listed_only_must_have: list[str] = Field(default_factory=list)
    matched_nice_to_have: list[str] = Field(default_factory=list)
    missing_must_have: list[str] = Field(default_factory=list)
    missing_nice_to_have: list[str] = Field(default_factory=list)
    requirement_alignments: list[RequirementAlignment] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    rubric_judgment: RubricJudgment | None = None
    llm_critique: str | None = None


class TelemetrySnapshot(BaseModel):
    device: str = "cpu"
    gpu_name: str | None = None
    vram_allocated_mb: float = 0.0
    vram_peak_mb: float = 0.0
    bi_encoder_model: str = ""
    cross_encoder_model: str = ""
    ingestion_ms: float = 0.0
    extraction_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0
