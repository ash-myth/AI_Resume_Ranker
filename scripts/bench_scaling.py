from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from resumeiq.config import PROJECT_ROOT
from resumeiq.extraction import extract_resume_profile
from resumeiq.ingestion import parse_document
from resumeiq.retrieval import SectionBiEncoder, analyze_jd, score_bm25
from resumeiq.retrieval.cache import clear_embedding_cache, get_embedding_cache
from resumeiq.schemas import ParsedResume

_BENCH_JD = (
    "Hiring a Machine Learning & Data Science Engineer. "
    "Required: Python, PyTorch, Scikit-learn, SQL, FastAPI, Docker, FAISS, RAG, "
    "Sentence-Transformers, Pandas, NumPy, XGBoost."
)


def _load_seed_resumes(data_dir: Path) -> list[ParsedResume]:
    seeds: list[ParsedResume] = []
    for path in sorted(data_dir.glob("*.txt")):
        seeds.append(extract_resume_profile(parse_document(path), use_ner=False))
    if not seeds:
        raise FileNotFoundError(f"No sample resumes found in {data_dir}")
    return seeds


def _build_synthetic_pool(seeds: list[ParsedResume], target_size: int) -> list[ParsedResume]:
    pool: list[ParsedResume] = []
    for idx in range(target_size):
        base = seeds[idx % len(seeds)]
        clone = base.model_copy(deep=True)
        clone.candidate_id = f"syn_{idx:04d}_{base.candidate_id}"
        clone.candidate_name = f"{base.candidate_name} #{idx + 1}"
        # Slightly perturb summary/raw text so synthetic candidates beyond the seed set are distinct entries
        if idx >= len(seeds):
            tag = f" [pool-variant-{idx}]"
            clone.raw_text = f"{clone.raw_text}{tag}"
            if clone.evidence_bullets:
                clone.evidence_bullets[0].text = f"{clone.evidence_bullets[0].text}{tag}"
        pool.append(clone)
    return pool


def run_scaling_benchmark(sizes: list[int], data_dir: Path) -> dict:
    seeds = _load_seed_resumes(data_dir)
    job_spec = analyze_jd(_BENCH_JD, title="ML Engineer")
    clauses = job_spec.requirement_clauses or [job_spec.raw_text]

    bi_encoder = SectionBiEncoder(use_cache=True)
    # Warm model load outside latency measurements
    clear_embedding_cache()
    _ = bi_encoder.score_with_alignments(seeds[:1], ["warmup requirement"])

    results: list[dict] = []
    for size in sizes:
        pool = _build_synthetic_pool(seeds, size)

        # Cold Stage-1 retrieval
        clear_embedding_cache()
        t0 = time.perf_counter()
        _ = score_bm25(pool, job_spec.raw_text)
        _ = bi_encoder.score_with_alignments(pool, clauses)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        cold_stats = get_embedding_cache().stats()

        # Warm (cached) Stage-1 retrieval
        t1 = time.perf_counter()
        _ = score_bm25(pool, job_spec.raw_text)
        _ = bi_encoder.score_with_alignments(pool, clauses)
        warm_ms = (time.perf_counter() - t1) * 1000.0
        warm_stats = get_embedding_cache().stats()

        mem_mb = cold_stats["memory_bytes"] / (1024 * 1024)
        speedup = round(cold_ms / max(warm_ms, 1e-3), 2)
        results.append(
            {
                "pool_size": size,
                "cold_stage1_ms": round(cold_ms, 2),
                "warm_stage1_ms": round(warm_ms, 2),
                "speedup_x": speedup,
                "cached_vectors": cold_stats["entries"],
                "vector_memory_mb": round(mem_mb, 3),
                "warm_cache_hits": warm_stats["hits"] - cold_stats["hits"],
                "warm_cache_misses": warm_stats["misses"] - cold_stats["misses"],
            }
        )

    return {
        "bi_encoder_model": bi_encoder.model_name,
        "device": bi_encoder.device,
        "sizes": sizes,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark cold vs cached Stage-1 retrieval scaling.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 50, 100, 250])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "sample_resumes")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    payload = run_scaling_benchmark(args.sizes, args.data_dir)
    print(f"\nModel: {payload['bi_encoder_model']} ({payload['device']})")
    print(f"{'Pool':>6s} | {'Cold (ms)':>10s} | {'Warm (ms)':>10s} | {'Speedup':>8s} | {'Vectors':>8s} | {'Mem (MB)':>9s}")
    print("-" * 66)
    for row in payload["results"]:
        print(
            f"{row['pool_size']:6d} | {row['cold_stage1_ms']:10.2f} | {row['warm_stage1_ms']:10.2f} "
            f"| {row['speedup_x']:7.2f}x | {row['cached_vectors']:8d} | {row['vector_memory_mb']:9.3f}"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
