from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from resumeiq.config import PROJECT_ROOT, get_settings  # noqa: E402
from resumeiq.eval.benchmark import BenchmarkSuiteResult, run_benchmark  # noqa: E402
from resumeiq.extraction import extract_resume_profile  # noqa: E402
from resumeiq.ingestion import parse_document  # noqa: E402
from resumeiq.retrieval import analyze_jd  # noqa: E402
from resumeiq.schemas import SeniorityTier  # noqa: E402
from resumeiq.scoring import rank_candidates  # noqa: E402
from resumeiq.ui.views import (  # noqa: E402
    render_compare_tab,
    render_eval_tab,
    render_inspector_tab,
    render_ranking_tab,
)

st.set_page_config(
    page_title="ResumeIQ | Hybrid IR Resume Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CSS_PATH = Path(__file__).resolve().parent / "src" / "resumeiq" / "ui" / "styles.css"
if _CSS_PATH.exists():
    st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

settings = get_settings()
device = settings.resolve_device()
sample_dir = PROJECT_ROOT / "data" / "sample_resumes"

with st.sidebar:
    st.markdown("### Pipeline Configuration")
    tier_choice = st.selectbox(
        "Target Seniority Calibration",
        options=["auto", "intern_entry", "mid_level", "senior_lead"],
        format_func=lambda x: {
            "auto": "Auto-detect from JD",
            "intern_entry": "Intern / Entry-Level",
            "mid_level": "Mid-Level (2-4 yrs)",
            "senior_lead": "Senior / Lead (4+ yrs)",
        }[x],
    )
    default_ce = settings.resolve_cross_encoder(device)
    other_ce = (
        settings.fast_cross_encoder_model
        if default_ce == settings.cross_encoder_model
        else settings.cross_encoder_model
    )
    reranker_choice = st.selectbox(
        "Stage-2 Neural Reranker",
        options=[default_ce, other_ce, "disabled"],
    )
    llm_choice = st.selectbox(
        "LLM-Rubric Judge (Opt-In)",
        options=["disabled", "groq", "nvidia"],
        format_func=lambda x: {
            "disabled": "Disabled (100% Local)",
            "groq": "Groq (Llama-3.3-70B Rubric)",
            "nvidia": "NVIDIA NIM (Llama-3.1-70B Rubric)",
        }[x],
    )
    use_ner = st.checkbox("Run Local Transformer NER", value=False)

    st.markdown("---")
    st.markdown("### Built-In Sample Corpus")
    load_sample_batch = st.button("Load Sample Demo Batch (7 Resumes)", disabled=not sample_dir.exists())

st.markdown(
    f"""
    <div class="riq-topbar">
        <div>
            <div class="riq-brand">ResumeIQ</div>
            <div class="riq-sub">Bullet MaxSim + Multi-Passage Cross-Encoder + Proof-Tiered Recruiter Scoring</div>
        </div>
        <div class="riq-pill-row">
            <span class="riq-pill">Device: {device.upper()}</span>
            <span class="riq-pill">Bi-Encoder: {settings.bi_encoder_model.split('/')[-1]}</span>
            <span class="riq-pill">Reranker: {reranker_choice.split('/')[-1]}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

default_jd = (
    "We are hiring a Data Science & Machine Learning Intern. "
    "Required skills: Python, Pandas, NumPy, Scikit-learn, SQL, Statistics, Probability, "
    "Classification, Regression, EDA, Model Evaluation, Matplotlib, Seaborn, Power BI. "
    "Preferred: PyTorch, TensorFlow, NLP, HuggingFace, FastAPI, Docker, RAG, FAISS."
)

col_jd, col_files = st.columns([1.15, 0.85])
with col_jd:
    jd_input = st.text_area("Target Job Description", value=st.session_state.get("jd_text", default_jd), height=180)
with col_files:
    uploaded = st.file_uploader(
        "Candidate Resumes (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    run_clicked = st.button("Run Extraction & Hybrid Ranking", type="primary", width="stretch")

if load_sample_batch:
    st.session_state["sample_paths"] = sorted(
        str(p) for p in sample_dir.iterdir() if p.suffix.lower() in {".pdf", ".docx", ".txt"}
    )
    st.session_state["jd_text"] = jd_input

if load_sample_batch or run_clicked:
    sources: list[tuple[str, bytes | Path]] = []
    if uploaded:
        sources = [(f.name, f.read()) for f in uploaded]
    elif st.session_state.get("sample_paths"):
        sources = [(Path(p).name, Path(p)) for p in st.session_state["sample_paths"]]

    if not jd_input.strip() or not sources:
        st.warning("Provide both a job description and at least one resume file.")
    else:
        llm_arg: Literal["groq", "nvidia"] | None = None if llm_choice == "disabled" else llm_choice  # type: ignore[assignment]
        tier_arg: SeniorityTier | None = None if tier_choice == "auto" else tier_choice  # type: ignore[assignment]
        use_ce = reranker_choice != "disabled"
        ce_model = None if not use_ce else reranker_choice

        with st.spinner("Running spatial layout parsing, proof-tiered extraction, and multi-passage reranking..."):
            parsed = [
                extract_resume_profile(
                    parse_document(src, filename=fname),
                    use_ner=use_ner,
                    llm_provider=llm_arg,
                )
                for fname, src in sources
            ]
            job_spec = analyze_jd(jd_input, seniority_override=tier_arg)
            evaluations, telemetry = rank_candidates(
                parsed,
                job_spec,
                use_cross_encoder=use_ce,
                cross_encoder_model=ce_model,
                llm_provider=llm_arg,
            )
            st.session_state["evaluations"] = evaluations
            st.session_state["job_spec"] = job_spec
            st.session_state["telemetry"] = telemetry

if "evaluations" in st.session_state:
    evaluations = st.session_state["evaluations"]
    job_spec = st.session_state["job_spec"]
    telemetry = st.session_state["telemetry"]

    top_ev = evaluations[0]
    avg_score = sum(e.scores.final_score for e in evaluations) / len(evaluations)
    st.markdown(
        f"""
        <div class="riq-kpi-grid">
            <div class="riq-kpi-card">
                <div class="riq-kpi-value">{len(evaluations)}</div>
                <div class="riq-kpi-label">Candidates Ranked</div>
            </div>
            <div class="riq-kpi-card">
                <div class="riq-kpi-value">{top_ev.parsed_resume.candidate_name}</div>
                <div class="riq-kpi-label">Top Candidate ({top_ev.scores.final_score:.1%})</div>
            </div>
            <div class="riq-kpi-card">
                <div class="riq-kpi-value">{avg_score:.1%}</div>
                <div class="riq-kpi-label">Pool Mean Score</div>
            </div>
            <div class="riq-kpi-card">
                <div class="riq-kpi-value">{telemetry.total_ms:.0f} ms</div>
                <div class="riq-kpi-label">End-to-End IR Latency</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_rank, tab_inspect, tab_compare, tab_eval = st.tabs(
        ["Ranking & Retrieval", "Candidate Inspector", "Side-by-Side Diff", "Evaluation & Ablation"]
    )
    with tab_rank:
        render_ranking_tab(evaluations, job_spec, telemetry)
    with tab_inspect:
        render_inspector_tab(evaluations)
    with tab_compare:
        render_compare_tab(evaluations)
    with tab_eval:
        bench_path = PROJECT_ROOT / "data" / "benchmark_results.json"
        bench_obj = None
        if st.button("Run Offline Benchmark on Sample Corpus"):
            with st.spinner("Running 4-strategy IR ablation..."):
                bench_obj = run_benchmark(sample_dir)
                bench_path.write_text(json.dumps(bench_obj.model_dump(), indent=2), encoding="utf-8")
        elif bench_path.exists():
            bench_obj = BenchmarkSuiteResult.model_validate_json(bench_path.read_text(encoding="utf-8"))
        render_eval_tab(bench_obj)
