from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from resumeiq.config import PROJECT_ROOT, get_settings
from resumeiq.eval.ground_truth import BENCHMARK_QUERIES, SAMPLE_CORPUS_GROUND_TRUTH
from resumeiq.eval.metrics import mean_reciprocal_rank, ndcg_at_k, precision_at_k, spearman_rho
from resumeiq.extraction import extract_resume_profile
from resumeiq.ingestion import parse_document
from resumeiq.retrieval import NeuralReranker, SectionBiEncoder, analyze_jd, score_bm25
from resumeiq.schemas import ParsedResume
from resumeiq.scoring import rank_candidates


class ExtractionReport(BaseModel):
    total_files: int
    name_exact_matches: int
    email_exact_matches: int
    gpa_mae: float
    internship_months_mae: float


class StrategyMetrics(BaseModel):
    strategy: str
    ndcg_at_3: float
    ndcg_at_5: float
    mrr: float
    precision_at_3: float
    spearman_rho: float
    avg_latency_ms: float


class BenchmarkSuiteResult(BaseModel):
    device: str
    gpu_name: str | None
    peak_vram_mb: float
    extraction: ExtractionReport
    ablation: list[StrategyMetrics]


def _load_corpus(data_dir: Path) -> tuple[list[ParsedResume], ExtractionReport]:
    resumes: list[ParsedResume] = []
    name_hits = 0
    email_hits = 0
    gpa_errs: list[float] = []
    intern_errs: list[float] = []

    for fname, gt in SAMPLE_CORPUS_GROUND_TRUTH.items():
        path = data_dir / fname
        if not path.exists():
            continue
        layout = parse_document(path)
        prof = extract_resume_profile(layout, use_ner=False)
        resumes.append(prof)

        if prof.candidate_name.lower() == gt.candidate_name.lower():
            name_hits += 1
        if (prof.contacts.email or None) == gt.email:
            email_hits += 1
        if gt.university_gpa is not None and prof.university_gpa is not None:
            gpa_errs.append(abs(prof.university_gpa - gt.university_gpa))
        elif gt.university_gpa is not None:
            gpa_errs.append(gt.university_gpa)
        intern_errs.append(abs(prof.internship_months - gt.internship_months))

    # Fallback if benchmarking a custom directory without ground-truth filenames
    if not resumes:
        for path in sorted(data_dir.iterdir()):
            if path.suffix.lower() in {".pdf", ".docx", ".txt"}:
                resumes.append(extract_resume_profile(parse_document(path), use_ner=False))

    report = ExtractionReport(
        total_files=len(resumes),
        name_exact_matches=name_hits,
        email_exact_matches=email_hits,
        gpa_mae=round(sum(gpa_errs) / max(1, len(gpa_errs)), 3),
        internship_months_mae=round(sum(intern_errs) / max(1, len(intern_errs)), 2),
    )
    return resumes, report


def _score_tfidf(resumes: list[ParsedResume], jd_text: str) -> list[float]:
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform([r.raw_text for r in resumes] + [jd_text]).toarray()
    sims = cosine_similarity(mat[:-1], mat[-1:]).ravel()
    return [float(x) for x in sims]


def run_benchmark(data_dir: Path | None = None) -> BenchmarkSuiteResult:
    target_dir = data_dir or (PROJECT_ROOT / "data" / "sample_resumes")
    settings = get_settings()
    device = settings.resolve_device()
    resumes, ext_report = _load_corpus(target_dir)
    if not resumes:
        raise FileNotFoundError(f"No benchmark resumes found in {target_dir}")

    bi_encoder = SectionBiEncoder(device=device)
    reranker = NeuralReranker(device=device)
    _ = bi_encoder.score_with_alignments(resumes[:1], ["warmup requirement"])
    _ = reranker.rerank(resumes[:1], "warmup query")

    strategies = ["TF-IDF Baseline", "BM25+ (Proof-Weighted)", "Bullet MaxSim (Bi-Encoder)", "Hybrid + Multi-Passage Reranker"]
    accum: dict[str, dict[str, list[float]]] = {
        s: {"ndcg3": [], "ndcg5": [], "mrr": [], "p3": [], "rho": [], "ms": []} for s in strategies
    }

    for q in BENCHMARK_QUERIES:
        gold_map = q.relevance
        job_spec = analyze_jd(q.jd_text, title=q.title)

        def _evaluate_order(
            strategy_name: str,
            scores_by_id: dict[str, float],
            elapsed_ms: float,
            rel_map: dict[str, float] = gold_map,
        ) -> None:
            ordered_ids = sorted(scores_by_id.keys(), key=lambda cid: scores_by_id[cid], reverse=True)
            ordered_rels = [rel_map.get(cid, 0.0) for cid in ordered_ids]
            all_ids = [r.candidate_id for r in resumes]
            accum[strategy_name]["ndcg3"].append(ndcg_at_k(ordered_rels, 3))
            accum[strategy_name]["ndcg5"].append(ndcg_at_k(ordered_rels, 5))
            accum[strategy_name]["mrr"].append(mean_reciprocal_rank(ordered_rels, threshold=2.0))
            accum[strategy_name]["p3"].append(precision_at_k(ordered_rels, 3, threshold=2.0))
            accum[strategy_name]["rho"].append(
                spearman_rho([scores_by_id[cid] for cid in all_ids], [rel_map.get(cid, 0.0) for cid in all_ids])
            )
            accum[strategy_name]["ms"].append(elapsed_ms)

        t0 = time.perf_counter()
        tfidf_s = _score_tfidf(resumes, q.jd_text)
        _evaluate_order("TF-IDF Baseline", {r.candidate_id: s for r, s in zip(resumes, tfidf_s, strict=True)}, (time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        bm25_s = score_bm25(resumes, q.jd_text)
        _evaluate_order("BM25+ (Proof-Weighted)", {r.candidate_id: float(s) for r, s in zip(resumes, bm25_s, strict=True)}, (time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        bi_s, _ = bi_encoder.score_with_alignments(resumes, job_spec.requirement_clauses)
        _evaluate_order("Bullet MaxSim (Bi-Encoder)", {r.candidate_id: float(s) for r, s in zip(resumes, bi_s, strict=True)}, (time.perf_counter() - t0) * 1000.0)

        evals, tel = rank_candidates(resumes, job_spec, use_cross_encoder=True)
        _evaluate_order(
            "Hybrid + Multi-Passage Reranker",
            {ev.parsed_resume.candidate_id: ev.scores.final_score for ev in evals},
            tel.total_ms,
        )

    ablation: list[StrategyMetrics] = []
    for s in strategies:
        d = accum[s]
        ablation.append(
            StrategyMetrics(
                strategy=s,
                ndcg_at_3=round(sum(d["ndcg3"]) / len(d["ndcg3"]), 4),
                ndcg_at_5=round(sum(d["ndcg5"]) / len(d["ndcg5"]), 4),
                mrr=round(sum(d["mrr"]) / len(d["mrr"]), 4),
                precision_at_3=round(sum(d["p3"]) / len(d["p3"]), 4),
                spearman_rho=round(sum(d["rho"]) / len(d["rho"]), 4),
                avg_latency_ms=round(sum(d["ms"]) / len(d["ms"]), 1),
            )
        )

    gpu_name = None
    peak_vram = 0.0
    if device == "cuda":
        import torch

        gpu_name = torch.cuda.get_device_name(0)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    return BenchmarkSuiteResult(
        device=device,
        gpu_name=gpu_name,
        peak_vram_mb=peak_vram,
        extraction=ext_report,
        ablation=ablation,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ResumeIQ extraction & IR ablation benchmark.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "sample_resumes")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    res = run_benchmark(args.data_dir)
    print(f"\nDevice: {res.device} ({res.gpu_name or 'CPU'}) | Peak VRAM: {res.peak_vram_mb} MB")
    print(
        f"Extraction ({res.extraction.total_files} resumes): "
        f"Name Exact={res.extraction.name_exact_matches}/{res.extraction.total_files}, "
        f"Email Exact={res.extraction.email_exact_matches}/{res.extraction.total_files}, "
        f"GPA MAE={res.extraction.gpa_mae}, Intern Months MAE={res.extraction.internship_months_mae}"
    )
    print("\nAblation Results:")
    for m in res.ablation:
        print(
            f"  {m.strategy:32s} | NDCG@3={m.ndcg_at_3:.4f} | NDCG@5={m.ndcg_at_5:.4f} "
            f"| MRR={m.mrr:.4f} | P@3={m.precision_at_3:.4f} | rho={m.spearman_rho:.4f} | {m.avg_latency_ms:.1f} ms"
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res.model_dump(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
