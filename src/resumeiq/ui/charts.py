from __future__ import annotations

import plotly.graph_objects as go

from resumeiq.eval.benchmark import BenchmarkSuiteResult
from resumeiq.schemas import CandidateEvaluation

_LAYOUT = dict(
    paper_bgcolor="#121826",
    plot_bgcolor="#121826",
    font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
    margin=dict(l=20, r=20, t=42, b=24),
)

_FEATURE_LABELS = [
    ("cross_encoder", "Cross-Encoder (Top-2 Passages)", "#3B82F6"),
    ("bi_encoder", "Requirement MaxSim", "#06B6D4"),
    ("bm25", "BM25+", "#6366F1"),
    ("must_have", "Proof-Weighted Skills", "#10B981"),
    ("nice_to_have", "Nice-to-Have Skills", "#34D399"),
    ("quantified_impact", "Quantified Impact", "#F59E0B"),
    ("project_depth", "Project Depth", "#A855F7"),
    ("experience", "Prod-Weighted Exp", "#8B5CF6"),
    ("academic", "Academics / GPA", "#94A3B8"),
    ("education", "Degree Level", "#64748B"),
]


def plot_score_attribution(evaluations: list[CandidateEvaluation]) -> go.Figure:
    """Stacked horizontal bar chart breaking down each candidate's additive score."""
    ordered = list(reversed(evaluations))
    names = [ev.parsed_resume.candidate_name for ev in ordered]

    fig = go.Figure()
    for key, label, color in _FEATURE_LABELS:
        vals = [ev.scores.contributions.get(key, 0.0) for ev in ordered]
        if sum(vals) <= 0:
            continue
        fig.add_trace(
            go.Bar(
                name=label,
                y=names,
                x=vals,
                orientation="h",
                marker=dict(color=color),
                hovertemplate=f"<b>%{{y}}</b><br>{label}: %{{x:.3f}}<extra></extra>",
            )
        )

    fig.update_layout(
        **_LAYOUT,
        barmode="stack",
        title=dict(text="Score Attribution by Recruiter & IR Signal", font=dict(size=14, color="#F8FAFC")),
        xaxis=dict(title="Additive Weighted Score", range=[0, 1.0], gridcolor="#1E293B", tickformat=".0%"),
        yaxis=dict(title="", gridcolor="#1E293B"),
        legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center", font=dict(size=10)),
        height=max(340, len(evaluations) * 48 + 110),
    )
    return fig


def plot_rank_shift(evaluations: list[CandidateEvaluation]) -> go.Figure:
    """Slope chart illustrating rank movement across BM25 -> Bullet MaxSim -> Cross-Encoder -> Final."""
    stages = ["BM25+", "Bullet MaxSim", "Multi-Passage CE", "Final Calibrated"]
    colors = ["#3B82F6", "#10B981", "#F59E0B", "#06B6D4", "#8B5CF6", "#EC4899", "#94A3B8"]

    fig = go.Figure()
    for idx, ev in enumerate(evaluations):
        ranks = [
            ev.scores.bm25_rank,
            ev.scores.bi_encoder_rank,
            ev.scores.cross_encoder_rank,
            ev.rank,
        ]
        fig.add_trace(
            go.Scatter(
                x=stages,
                y=ranks,
                mode="lines+markers+text",
                name=ev.parsed_resume.candidate_name,
                text=[str(r) for r in ranks],
                textposition="top center",
                line=dict(color=colors[idx % len(colors)], width=2.2),
                marker=dict(size=7),
            )
        )

    n = max(len(evaluations), 2)
    fig.update_layout(
        **_LAYOUT,
        title=dict(text="Retrieval Stage Rank Shift (1 = Top Rank)", font=dict(size=14, color="#F8FAFC")),
        yaxis=dict(title="Rank", autorange="reversed", dtick=1, range=[n + 0.5, 0.5], gridcolor="#1E293B"),
        xaxis=dict(gridcolor="#1E293B"),
        legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center", font=dict(size=10)),
        height=max(340, n * 48 + 110),
    )
    return fig


def plot_ablation_comparison(bench: BenchmarkSuiteResult) -> go.Figure:
    """Grouped bar chart comparing retrieval strategies on NDCG@3, NDCG@5, and MRR."""
    strategies = [m.strategy for m in bench.ablation]
    fig = go.Figure()
    metrics = [
        ("NDCG@3", [m.ndcg_at_3 for m in bench.ablation], "#3B82F6"),
        ("NDCG@5", [m.ndcg_at_5 for m in bench.ablation], "#06B6D4"),
        ("MRR", [m.mrr for m in bench.ablation], "#10B981"),
    ]
    for name, vals, color in metrics:
        fig.add_trace(
            go.Bar(
                name=name,
                x=strategies,
                y=vals,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                marker=dict(color=color),
            )
        )

    fig.update_layout(
        **_LAYOUT,
        barmode="group",
        title=dict(text="Offline Retrieval Ablation on Sample Corpus", font=dict(size=14, color="#F8FAFC")),
        yaxis=dict(title="Metric Score", range=[0, 1.12], gridcolor="#1E293B"),
        xaxis=dict(gridcolor="#1E293B"),
        legend=dict(orientation="h", y=-0.20, x=0.5, xanchor="center"),
        height=360,
    )
    return fig
