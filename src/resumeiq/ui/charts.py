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


def plot_v4_model_progression(v4_metrics: dict) -> go.Figure:
    """Grouped bar chart comparing v3.0 vs v4.0 models on held-out multi-domain suites."""
    models_dict = v4_metrics.get("models") or {}
    preferred_order = [
        ("bge_small_base", "Base BGE-Small"),
        ("resumeiq_bge_small_v1", "Bi-Enc v1 (MNRL)"),
        ("resumeiq_bge_small_v2", "Bi-Enc v2 (Distilled)"),
        ("minilm_reranker_base", "Base MiniLM CE"),
        ("resumeiq_minilm_reranker_v1", "MiniLM CE v1 (CPU)"),
        ("bge_reranker_base", "Base BGE Reranker"),
        ("resumeiq_reranker_v1", "BGE Reranker v1"),
    ]
    labels, roc_vals, ndcg_vals, rho_vals = [], [], [], []
    for key, display in preferred_order:
        entry = models_dict.get(key)
        if not isinstance(entry, dict):
            continue
        test_m = entry.get("test") if isinstance(entry.get("test"), dict) else entry
        if "fit_roc_auc" not in test_m:
            continue
        labels.append(display)
        roc_vals.append(float(test_m.get("fit_roc_auc", 0.0)))
        ndcg_vals.append(float(test_m.get("hard_ndcg_at_5", test_m.get("ranking_ndcg_at_5", 0.0))))
        rho_vals.append(float(test_m.get("netsol_spearman_rho", 0.0)))

    fig = go.Figure()
    for name, vals, color in [
        ("Binary ROC-AUC (1,315 pairs)", roc_vals, "#3B82F6"),
        ("Hard NDCG@5 (1v15 BM25)", ndcg_vals, "#06B6D4"),
        ("Netsol Spearman ρ (153 pairs)", rho_vals, "#10B981"),
    ]:
        fig.add_trace(
            go.Bar(
                name=name,
                x=labels,
                y=vals,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                marker=dict(color=color),
            )
        )

    y_min = min(0.0, min(rho_vals, default=0.0) - 0.1)
    fig.update_layout(
        **_LAYOUT,
        barmode="group",
        title=dict(text="Held-Out Model Progression (Base → v3.0 → v4.0 Distilled)", font=dict(size=14, color="#F8FAFC")),
        yaxis=dict(title="Metric Score", range=[y_min, 1.12], gridcolor="#1E293B"),
        xaxis=dict(gridcolor="#1E293B"),
        legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center", font=dict(size=10)),
        height=390,
    )
    return fig


def plot_scaling_latency(scaling_data: dict) -> go.Figure:
    """Compare cold vs warm (SHA-256 cached) Stage-1 Bi-Encoder latency across pool sizes."""
    rows = scaling_data.get("results") or []
    sizes = [f"N={r.get('pool_size')}" for r in rows]
    cold = [float(r.get("cold_stage1_ms", 0.0)) for r in rows]
    warm = [float(r.get("warm_stage1_ms", 0.0)) for r in rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Cold Encode (ms)",
            x=sizes,
            y=cold,
            text=[f"{v:.1f}" for v in cold],
            textposition="outside",
            marker=dict(color="#6366F1"),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Warm Cached (ms)",
            x=sizes,
            y=warm,
            text=[f"{v:.1f}" for v in warm],
            textposition="outside",
            marker=dict(color="#10B981"),
        )
    )
    fig.update_layout(
        **_LAYOUT,
        barmode="group",
        title=dict(text="Stage-1 Latency: Cold vs SHA-256 Cached Embeddings", font=dict(size=14, color="#F8FAFC")),
        yaxis=dict(title="Latency (ms)", gridcolor="#1E293B"),
        xaxis=dict(gridcolor="#1E293B"),
        legend=dict(orientation="h", y=-0.24, x=0.5, xanchor="center"),
        height=330,
    )
    return fig
