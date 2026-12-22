from __future__ import annotations

import pandas as pd
import streamlit as st

from resumeiq.eval.benchmark import BenchmarkSuiteResult
from resumeiq.schemas import CandidateEvaluation, JobSpec, TelemetrySnapshot
from resumeiq.ui.charts import (
    plot_ablation_comparison,
    plot_rank_shift,
    plot_scaling_latency,
    plot_score_attribution,
    plot_v4_model_progression,
)


def render_ranking_tab(
    evaluations: list[CandidateEvaluation],
    job_spec: JobSpec,
    telemetry: TelemetrySnapshot,
    run_logs: list[str] | None = None,
) -> None:
    st.caption(
        f"Seniority: `{job_spec.seniority_tier}` | "
        f"Must-Have Skills ({len(job_spec.must_have_skills)}): {', '.join(job_spec.must_have_skills[:12]) or 'None detected'}"
    )

    rows = []
    for ev in evaluations:
        r = ev.parsed_resume
        s = ev.scores
        sig = r.recruiter_signals
        rows.append(
            {
                "Rank": ev.rank,
                "Candidate": r.candidate_name,
                "Fit Tier": ev.fit_tier,
                "Overall": round(s.final_score * 100, 1),
                "Cross-Enc": round(s.cross_encoder_score * 100, 1),
                "Req MaxSim": round(s.bi_encoder_sim * 100, 1),
                "Proven Skills": round(s.proof_weighted_must_have * 100, 1),
                "Impact %": round(s.quantified_impact_score * 100, 1),
                "Evidence Ratio": round(s.evidence_ratio_score * 100, 1),
                "Exp (Prod/Guided)": f"{r.full_time_months + sig.authentic_internship_months}m / {sig.guided_training_months}m",
                "Projects": len(r.projects),
                "GPA": r.university_gpa,
            }
        )

    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Overall": st.column_config.ProgressColumn("Overall %", min_value=0, max_value=100, format="%.1f%%"),
            "Cross-Enc": st.column_config.ProgressColumn("Cross-Enc %", min_value=0, max_value=100, format="%.1f%%"),
            "Req MaxSim": st.column_config.ProgressColumn("MaxSim %", min_value=0, max_value=100, format="%.1f%%"),
            "Proven Skills": st.column_config.ProgressColumn("Proven Skills %", min_value=0, max_value=100, format="%.1f%%"),
            "Impact %": st.column_config.ProgressColumn("Impact %", min_value=0, max_value=100, format="%.1f%%"),
            "Evidence Ratio": st.column_config.ProgressColumn("Evidence %", min_value=0, max_value=100, format="%.1f%%"),
            "GPA": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export Rankings CSV",
        data=csv_bytes,
        file_name="resumeiq_rankings.csv",
        mime="text/csv",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_score_attribution(evaluations), width="stretch")
    with c2:
        st.plotly_chart(plot_rank_shift(evaluations), width="stretch")

    with st.expander("Pipeline Inference & Hardware Telemetry"):
        t1, t2, t3, t4, t5, t6 = st.columns(6)
        t1.metric("Device", telemetry.gpu_name or telemetry.device.upper())
        t2.metric("Peak VRAM", f"{telemetry.vram_peak_mb:.0f} MB")
        t3.metric("Ingestion (Parse / OCR)", f"{telemetry.ingestion_ms:.0f} ms")
        t4.metric("Retrieval (BM25+ & MaxSim)", f"{telemetry.retrieval_ms:.0f} ms")
        t5.metric("Multi-Passage Cross-Enc", f"{telemetry.rerank_ms:.0f} ms")
        t6.metric("End-to-End Total", f"{telemetry.total_ms:.0f} ms")

    if run_logs:
        with st.expander("Pipeline Execution Logs (Summary)", expanded=False):
            st.code("\n".join(run_logs), language="text")


def render_inspector_tab(evaluations: list[CandidateEvaluation]) -> None:
    names = [f"#{ev.rank} — {ev.parsed_resume.candidate_name} ({ev.scores.final_score:.1%})" for ev in evaluations]
    selected_idx = st.selectbox("Select Candidate", range(len(names)), format_func=lambda i: names[i])
    ev = evaluations[selected_idx]
    r = ev.parsed_resume
    s = ev.scores
    sig = r.recruiter_signals

    st.markdown(
        f"""
        <div class="riq-panel">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <h3 style="margin:0; color:#F8FAFC;">{r.candidate_name}</h3>
                    <div style="font-family:'JetBrains Mono', monospace; font-size:0.76rem; color:#64748B; margin-top:4px;">
                        Source: {r.candidate_id} | Ingestion: {r.ingestion_source} | Name resolver: {r.name_source} (conf={r.name_confidence:.2f})
                    </div>
                </div>
                <div class="riq-pill">{ev.fit_tier} · {s.final_score:.1%}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Cross-Encoder", f"{s.cross_encoder_score:.1%}", f"Rank #{s.cross_encoder_rank}")
    m2.metric("Req MaxSim", f"{s.bi_encoder_sim:.1%}", f"Rank #{s.bi_encoder_rank}")
    m3.metric("Quantified Impact", f"{s.quantified_impact_score:.1%}")
    m4.metric("Evidence Ratio", f"{s.evidence_ratio_score:.1%}")
    m5.metric("Prod / Guided", f"{r.full_time_months + sig.authentic_internship_months}m / {sig.guided_training_months}m")
    m6.metric("University GPA", f"{r.university_gpa:.2f}" if r.university_gpa else "N/A")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Contacts & Profiles**")
        for lbl, val in [
            ("Email", r.contacts.email),
            ("Phone", r.contacts.phone),
            ("GitHub", r.contacts.github),
            ("LinkedIn", r.contacts.linkedin),
            ("LeetCode", r.contacts.leetcode),
        ]:
            if val:
                st.markdown(f"- **{lbl}:** `{val}`")

        st.markdown("**Verified Must-Have Skills (Proven in Work / Projects)**")
        proven_html = " ".join(f"<span class='riq-tag riq-tag-match'>{x}</span>" for x in ev.proven_must_have)
        st.markdown(proven_html or "`None`", unsafe_allow_html=True)

        if ev.listed_only_must_have:
            st.markdown("**Skills-List Only (Unverified in Bullets, 0.45x weight)**")
            listed_html = " ".join(f"<span class='riq-tag riq-tag-neutral'>{x}</span>" for x in ev.listed_only_must_have)
            st.markdown(listed_html, unsafe_allow_html=True)

        st.markdown("**Missing Must-Have Skills**")
        miss_html = " ".join(f"<span class='riq-tag riq-tag-miss'>{x}</span>" for x in ev.missing_must_have)
        st.markdown(miss_html or "`Full coverage`", unsafe_allow_html=True)

    with col_right:
        st.markdown("**Requirement-to-Bullet Late-Interaction Matches**")
        if ev.requirement_alignments:
            for al in ev.requirement_alignments[:4]:
                st.markdown(
                    f"<div class='riq-evidence'><b>JD:</b> {al.requirement[:110]}<br>"
                    f"<b>[{al.section}, sim={al.similarity:.2f}]:</b> {al.matched_bullet[:210]}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No bullet-level alignments captured.")

        if ev.rubric_judgment:
            st.markdown(f"**LLM-Rubric Judge ({ev.rubric_judgment.overall_rubric_score:.1%})**")
            if ev.rubric_judgment.summary:
                st.info(ev.rubric_judgment.summary)
            rub_rows = [
                {
                    "Criterion": c.criterion,
                    "Score (0-3)": c.score,
                    "Quote Verified": "Yes" if c.verified_in_resume else "Unverified",
                    "Evidence Quote": c.evidence_quote[:120],
                }
                for c in ev.rubric_judgment.criteria
            ]
            st.dataframe(pd.DataFrame(rub_rows), width="stretch", hide_index=True)

        if r.projects:
            with st.expander(f"Extracted Projects ({len(r.projects)})"):
                for p in r.projects:
                    flags = []
                    if p.has_quantified_impact:
                        flags.append("quantified")
                    if p.has_live_deployment:
                        flags.append("deployed")
                    tag_str = f" [{' · '.join(flags)}]" if flags else ""
                    st.markdown(f"- **{p.title}**{tag_str}")
                    if p.tech_stack:
                        st.caption(f"Stack: {', '.join(p.tech_stack)}")


def render_compare_tab(evaluations: list[CandidateEvaluation]) -> None:
    if len(evaluations) < 2:
        st.info("Upload at least 2 candidates to compare side by side.")
        return

    names = [f"#{ev.rank} — {ev.parsed_resume.candidate_name}" for ev in evaluations]
    c1, c2 = st.columns(2)
    with c1:
        idx_a = st.selectbox("Candidate A", range(len(names)), index=0, format_func=lambda i: names[i])
    with c2:
        idx_b = st.selectbox("Candidate B", range(len(names)), index=1, format_func=lambda i: names[i])

    a, b = evaluations[idx_a], evaluations[idx_b]
    sa, sb = a.parsed_resume.recruiter_signals, b.parsed_resume.recruiter_signals
    comp_rows = [
        ("Overall Calibrated Score", f"{a.scores.final_score:.1%}", f"{b.scores.final_score:.1%}"),
        ("Multi-Passage Cross-Encoder", f"{a.scores.cross_encoder_score:.1%}", f"{b.scores.cross_encoder_score:.1%}"),
        ("Requirement MaxSim", f"{a.scores.bi_encoder_sim:.1%}", f"{b.scores.bi_encoder_sim:.1%}"),
        ("Proof-Weighted Must-Have", f"{a.scores.proof_weighted_must_have:.1%}", f"{b.scores.proof_weighted_must_have:.1%}"),
        ("Quantified Impact Density", f"{a.scores.quantified_impact_score:.1%}", f"{b.scores.quantified_impact_score:.1%}"),
        ("Evidence Bullet Ratio", f"{a.scores.evidence_ratio_score:.1%}", f"{b.scores.evidence_ratio_score:.1%}"),
        ("Project Depth", f"{a.scores.project_depth_score:.1%}", f"{b.scores.project_depth_score:.1%}"),
        ("Authentic / Guided Months", f"{a.parsed_resume.full_time_months + sa.authentic_internship_months}m / {sa.guided_training_months}m", f"{b.parsed_resume.full_time_months + sb.authentic_internship_months}m / {sb.guided_training_months}m"),
        ("University GPA", str(a.parsed_resume.university_gpa or "N/A"), str(b.parsed_resume.university_gpa or "N/A")),
    ]
    st.table(pd.DataFrame(comp_rows, columns=["Dimension", a.parsed_resume.candidate_name, b.parsed_resume.candidate_name]))

    proven_a = {s.canonical_name for s in a.parsed_resume.skills if s.proven_in_experience_or_projects}
    proven_b = {s.canonical_name for s in b.parsed_resume.skills if s.proven_in_experience_or_projects}
    u1, u2, u3 = st.columns(3)
    u1.markdown(f"**Proven Only by {a.parsed_resume.candidate_name}**")
    u1.write(", ".join(sorted(proven_a - proven_b)) or "None")
    u2.markdown("**Proven by Both**")
    u2.write(", ".join(sorted(proven_a & proven_b)) or "None")
    u3.markdown(f"**Proven Only by {b.parsed_resume.candidate_name}**")
    u3.write(", ".join(sorted(proven_b - proven_a)) or "None")


def render_eval_tab(
    bench: BenchmarkSuiteResult | None,
    v4_metrics: dict | None = None,
    fairness_data: dict | None = None,
    scaling_data: dict | None = None,
) -> None:
    if bench is None and not v4_metrics and not fairness_data and not scaling_data:
        st.info("Run the offline evaluation benchmark to compare TF-IDF vs BM25+ vs Bullet MaxSim vs Multi-Passage Reranker.")
        return

    if bench is not None:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Name Extraction Exact", f"{bench.extraction.name_exact_matches}/{bench.extraction.total_files}")
        e2.metric("Email Extraction Exact", f"{bench.extraction.email_exact_matches}/{bench.extraction.total_files}")
        e3.metric("University GPA MAE", f"{bench.extraction.gpa_mae:.3f}")
        e4.metric("Peak CUDA VRAM", f"{bench.peak_vram_mb:.0f} MB")

        st.plotly_chart(plot_ablation_comparison(bench), width="stretch")

        ab_rows = [
            {
                "Strategy": m.strategy,
                "NDCG@3": m.ndcg_at_3,
                "NDCG@5": m.ndcg_at_5,
                "MRR": m.mrr,
                "Precision@3": m.precision_at_3,
                "Spearman rho": m.spearman_rho,
                "Avg Latency (ms)": m.avg_latency_ms,
            }
            for m in bench.ablation
        ]
        st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)

    if v4_metrics and v4_metrics.get("models"):
        st.markdown("---")
        st.markdown("### Held-Out Multi-Domain Model Progression (v3.0 → v4.0 Distillation)")
        st.plotly_chart(plot_v4_model_progression(v4_metrics), width="stretch")
        prog_rows = []
        for model_key, entry in v4_metrics["models"].items():
            tm = entry.get("test") if isinstance(entry.get("test"), dict) else entry
            if not isinstance(tm, dict) or "fit_roc_auc" not in tm:
                continue
            prog_rows.append(
                {
                    "Model": model_key,
                    "ROC-AUC (1,315)": tm.get("fit_roc_auc"),
                    "PR-AUC": tm.get("fit_pr_auc"),
                    "Cos/Score Margin": tm.get("good_vs_nofit_margin"),
                    "ECE": tm.get("ece"),
                    "3-Class ρ (1,759)": tm.get("ordinal_spearman_rho"),
                    "Hard NDCG@5 (1v15)": tm.get("hard_ndcg_at_5"),
                    "Hard MRR": tm.get("hard_mrr"),
                    "Netsol ρ (153)": tm.get("netsol_spearman_rho"),
                }
            )
        if prog_rows:
            st.dataframe(pd.DataFrame(prog_rows), width="stretch", hide_index=True)

        meta_test = (v4_metrics.get("meta_ranker_summary") or {}).get("test")
        if isinstance(meta_test, dict) and meta_test:
            st.markdown("#### Meta-Ranker Calibration Comparison (Test, GroupKFold OOF)")
            meta_rows = [
                {
                    "Ranker": name,
                    "ROC-AUC (1,315)": vals.get("fit_roc_auc"),
                    "PR-AUC": vals.get("fit_pr_auc"),
                    "3-Class ρ (1,759)": vals.get("ordinal_spearman_rho"),
                    "Kendall τ": vals.get("ordinal_kendall_tau"),
                    "ECE (↓)": vals.get("ece"),
                    "Netsol ρ (153)": vals.get("netsol_spearman_rho"),
                }
                for name, vals in meta_test.items()
                if isinstance(vals, dict)
            ]
            if meta_rows:
                st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        if fairness_data and fairness_data.get("checks"):
            st.markdown("### Responsible AI: Fairness & Robustness Audit")
            badge = "PASS" if fairness_data.get("overall_passed") else "REVIEW"
            st.caption(f"Status: **{badge}** — {fairness_data.get('summary', '')}")
            f_rows = [
                {
                    "Check": c.get("name"),
                    "Status": "PASS" if c.get("passed") else "FAIL",
                    "Metric": f"{c.get('metric_name')}={c.get('metric_value')}",
                    "Threshold": c.get("threshold"),
                }
                for c in fairness_data["checks"]
            ]
            st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)
    with c_right:
        if scaling_data and scaling_data.get("results"):
            st.markdown("### Caching & Latency Scaling")
            st.plotly_chart(plot_scaling_latency(scaling_data), width="stretch")
