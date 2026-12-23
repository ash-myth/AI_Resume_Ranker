"""ResumeIQ v4.1 Phase 3: Qwen2.5-3B-Instruct 4-bit QLoRA sequence reranker.

Self-contained Kaggle T4 training and evaluation script designed for apples-to-apples
comparison against ResumeIQ v4.0 (`train_v4_kaggle.py`, composite 0.7498):
  - Identical dataset loading (`cnamuangtoun/resume-job-description-fit` + `netsol/resume-score-details`)
  - Identical SHA-256 deduplication against `test_3class` & `netsol_val`
  - Identical JD-grouped `val_fit` split (`val_jd_frac=0.15`, `seed=42`)
  - Identical BM25+ ranking pools (`1v7` random + `1v15` hard negative) and 4-suite evaluation metrics
  - Causal decoder LLM reranking (`Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4 QLoRA, `max_length=1024`)
    with structured prompt, dynamic multiple-of-8 padding, FP32-cast label-smoothed BCE + RankNet
    pairwise loss, and best-epoch LoRA adapter saving by `val_composite`.

Outputs written to `--output-root` (default `/kaggle/working`):
  - `qwen3b_reranker_adapter/` (LoRA adapter + `score` head + tokenizer)
  - `qwen_preds.npz` (`val_logits`, `test_logits`, `netsol_logits`, `train_logits`,
    `val_labels`, `test_labels`, `netsol_labels`, `val_jd_hashes`, `test_jd_hashes`)
  - `qwen_v4_1_metrics.json` (4-suite metrics, epoch history, Platt params, runtime, config)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
LABEL_TO_SCORE = {"Good Fit": 1.0, "Potential Fit": 0.5, "No Fit": 0.0}
V4_0_BASELINE_COMPOSITE = 0.7498
_START_TIME = time.time()

PROMPT_PREFIX = (
    "Evaluate candidate-job fit (0=No Fit, 0.5=Potential Fit, 1=Good Fit).\n"
    "Judge required skills proven in work/projects, years of experience gap, and concrete impact.\n\n"
    "[JOB DESCRIPTION]\n"
)
PROMPT_MID = "\n\n[CANDIDATE RESUME]\n"
PROMPT_SUFFIX = "\n\nFit score:"


def _log_step(msg: str) -> None:
    elapsed = time.time() - _START_TIME
    mins, secs = divmod(int(elapsed), 60)
    print(f"[STEP {mins:02d}:{secs:02d}] {msg}", flush=True)


def _log_resources(label: str = "") -> None:
    disk_path = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
    usage = shutil.disk_usage(disk_path)
    free_gb = usage.free / (1024**3)
    gpu_info = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            parts = []
            for idx in range(torch.cuda.device_count()):
                alloc = torch.cuda.memory_allocated(idx) / (1024**3)
                total = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
                parts.append(f"gpu{idx}={alloc:.1f}/{total:.1f}GB")
            gpu_info = ", ".join(parts)
    except Exception:
        pass
    prefix = f"{label} | " if label else ""
    _log_step(f"{prefix}disk_free={free_gb:.1f}GB | {gpu_info}")


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _version_tuple(version_str: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", str(version_str))
    return tuple(int(n) for n in nums[:3]) if nums else (0,)


def _ensure_dependencies(skip_install: bool = False) -> None:
    if skip_install:
        return

    required = [
        ("peft", "peft>=0.11.0", (0, 11, 0)),
        ("bitsandbytes", "bitsandbytes>=0.43.0", (0, 43, 0)),
        ("datasets", "datasets>=2.18.0", (2, 18, 0)),
        ("accelerate", "accelerate>=0.30.0", (0, 30, 0)),
        ("rank_bm25", "rank-bm25>=0.2.2", None),
        ("sklearn", "scikit-learn", None),
        ("scipy", "scipy", None),
        ("huggingface_hub", "huggingface-hub", None),
        ("transformers", "transformers>=4.43.0", (4, 43, 0)),
    ]
    missing: list[str] = []
    for mod, pkg, min_ver in required:
        try:
            imported = __import__(mod)
            if min_ver is not None:
                cur_ver = _version_tuple(getattr(imported, "__version__", "0"))
                if cur_ver < min_ver:
                    missing.append(pkg)
        except Exception:
            missing.append(pkg)

    if missing:
        _log_step(f"Installing missing/outdated dependencies: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Exact v4.0 hashing, text helpers, dataset loading, and leak-free splits
# ---------------------------------------------------------------------------


def _norm_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _text_hash(text: str) -> str:
    return hashlib.sha256(_norm_for_hash(text).encode("utf-8", errors="ignore")).hexdigest()


def _pair_hash(jd: str, res: str) -> str:
    key = f"{_norm_for_hash(jd)}|||{_norm_for_hash(res)}"
    return hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()


def _clean_text(text: str, max_chars: int = 1600) -> str:
    return re.sub(r"\s+", " ", text or "").strip()[:max_chars]


def _clean_multiline(text: str, max_chars: int) -> str:
    norm = re.sub(r"\r\n?", "\n", (text or "").strip())
    norm = re.sub(r"[ \t]+", " ", norm)
    norm = re.sub(r"\n{3,}", "\n\n", norm)
    return norm[:max_chars].strip()


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]{2,}", (text or "").lower())


def format_qwen_prompt(jd_raw: str, res_raw: str) -> str:
    """Format candidate-job pair using the structured v4.1 Qwen prompt."""
    jd_text = _clean_multiline(jd_raw, 2000)
    res_text = _clean_multiline(res_raw, 2800)
    return f"{PROMPT_PREFIX}{jd_text}{PROMPT_MID}{res_text}{PROMPT_SUFFIX}"


@dataclass
class PairRow:
    jd_raw: str
    res_raw: str
    jd_bi: str
    res_bi: str
    label: float
    source: str
    jd_hash: str
    res_hash: str
    p_hash: str
    label_name: str = ""


def _make_pair_row(jd: str, res: str, label: float, source: str, label_name: str = "") -> PairRow:
    return PairRow(
        jd_raw=jd,
        res_raw=res,
        jd_bi=_clean_text(jd, 1400),
        res_bi=_clean_text(res, 1600),
        label=float(label),
        source=source,
        jd_hash=_text_hash(jd),
        res_hash=_text_hash(res),
        p_hash=_pair_hash(jd, res),
        label_name=label_name,
    )


def _load_fit_dataset():
    from datasets import load_dataset

    try:
        return load_dataset("cnamuangtoun/resume-job-description-fit"), "structured"
    except Exception as exc:
        _log_step(f"Primary fit dataset unavailable ({exc}); falling back to facehuggerapoorv/resume-jd-match")
        return load_dataset("facehuggerapoorv/resume-jd-match"), "tagged"


def _parse_fit_row(row: dict[str, Any], mode: str) -> tuple[str, str, str] | None:
    label = str(row.get("label", "")).strip()
    if label not in LABEL_TO_SCORE:
        return None
    if mode == "structured":
        jd = str(row.get("job_description_text", "")).strip()
        res = str(row.get("resume_text", "")).strip()
        return (jd, res, label) if jd and res else None

    segments = re.findall(r"<<(.*?)>>", str(row.get("text", "")), flags=re.S)
    if len(segments) >= 2:
        jd, res = segments[0].strip(), segments[1].strip()
        return (jd, res, label) if jd and res else None
    return None


def _load_netsol_records(seed: int = 42, max_records: int | None = None) -> tuple[list[PairRow], list[PairRow]]:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    _log_step("Downloading netsol/resume-score-details JSON records...")
    json_paths: list[Path] = []
    try:
        snap_dir = snapshot_download(
            repo_id="netsol/resume-score-details",
            repo_type="dataset",
            allow_patterns=["*.json", "**/*.json"],
        )
        json_paths = sorted(Path(snap_dir).rglob("*.json"))
    except Exception as exc:
        _log_step(f"snapshot_download failed ({exc}); falling back to threaded hf_hub_download")
        api = HfApi()
        files = sorted(
            f for f in api.list_repo_files("netsol/resume-score-details", repo_type="dataset") if f.endswith(".json")
        )
        if max_records is not None:
            files = files[: max_records * 2]

        def _dl(fname: str) -> Path | None:
            try:
                return Path(hf_hub_download("netsol/resume-score-details", fname, repo_type="dataset"))
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_dl, f) for f in files]
            for fut in as_completed(futs):
                p = fut.result()
                if p is not None:
                    json_paths.append(p)
        json_paths.sort()

    records: list[PairRow] = []
    for local_p in json_paths:
        try:
            obj = json.loads(local_p.read_text(encoding="utf-8"))
            inp = obj.get("input", {})
            out = obj.get("output", {})
            jd = str(inp.get("job_description", "")).strip()
            res = str(inp.get("resume", "")).strip()
            agg = (out.get("scores") or {}).get("aggregated_scores") or {}
            macro = float(agg.get("macro_scores", 0.0))
            micro = float(agg.get("micro_scores", 0.0))
            score_norm = max(0.0, min(1.0, ((macro + micro) / 2.0) / 10.0))
            if len(jd) > 80 and len(res) > 80:
                records.append(_make_pair_row(jd, res, score_norm, source="netsol", label_name="continuous"))
        except Exception:
            continue

    rng = random.Random(seed)
    rng.shuffle(records)
    if max_records is not None and len(records) > max_records:
        records = records[:max_records]
    split_idx = int(len(records) * 0.85)
    return records[:split_idx], records[split_idx:]


def _build_synthetic_splits(seed: int = 42) -> dict[str, Any]:
    """Deterministic tiny synthetic splits for offline --synthetic smoke tests."""
    rng = random.Random(seed)
    domains = [
        ("python machine learning pytorch transformers nlp llm", "data science statistics sql pandas"),
        ("react typescript nextjs frontend css tailwind", "html javascript graphql redux testing"),
        ("kubernetes docker terraform aws devops cicd", "linux monitoring prometheus helm ansible"),
        ("java spring microservices kafka postgresql redis", "rest api distributed systems grpc junit"),
        ("accounting gaap audit financial reporting excel", "tax reconciliation sap erp budget"),
        ("nursing patient care clinical triage emr hipaa", "hospital medication vital signs icu"),
    ]
    train_fit: list[PairRow] = []
    val_fit: list[PairRow] = []
    test_3class: list[PairRow] = []
    netsol_train: list[PairRow] = []
    netsol_val: list[PairRow] = []

    def _mk_pair(dom_idx: int, label_name: str, salt: int, target_list: list[PairRow], source: str = "fit") -> None:
        core, aux = domains[dom_idx]
        other_core, other_aux = domains[(dom_idx + 1 + (salt % 5)) % len(domains)]
        jd = (
            f"Senior Role {dom_idx}-{salt}. Requirements: strong experience in {core}. "
            f"Preferred skills: {aux}. Build scalable production systems with 3+ years experience."
        )
        if label_name == "Good Fit":
            res = (
                f"Candidate {salt}\nSkills: {core} {aux}\n"
                f"Experience: Led production systems using {core}. Delivered 35% latency improvement with {aux}."
            )
            lbl = 1.0
        elif label_name == "Potential Fit":
            res = (
                f"Candidate {salt}\nSkills: {core.split()[0]} {aux}\n"
                f"Experience: Worked adjacent to {core.split()[0]} and {other_core.split()[0]} projects."
            )
            lbl = 0.5
        else:
            res = (
                f"Candidate {salt}\nSkills: {other_core} {other_aux}\n"
                f"Experience: Managed {other_core} operations and delivered {other_aux} reporting."
            )
            lbl = 0.0
        target_list.append(_make_pair_row(jd, res, lbl, source=source, label_name=label_name))

    for i in range(18):
        d = i % len(domains)
        _mk_pair(d, "Good Fit", i, train_fit)
        _mk_pair(d, "Potential Fit", i + 100, train_fit)
        _mk_pair(d, "No Fit", i + 200, train_fit)

    for i in range(6):
        d = i % len(domains)
        _mk_pair(d, "Good Fit", 1000 + i, val_fit)
        _mk_pair(d, "Potential Fit", 1100 + i, val_fit)
        _mk_pair(d, "No Fit", 1200 + i, val_fit)

    for i in range(8):
        d = i % len(domains)
        _mk_pair(d, "Good Fit", 2000 + i, test_3class)
        _mk_pair(d, "Potential Fit", 2100 + i, test_3class)
        _mk_pair(d, "No Fit", 2200 + i, test_3class)

    for i in range(36):
        d = i % len(domains)
        core, aux = domains[d]
        other_core, _ = domains[(d + 2) % len(domains)]
        score = [0.25, 0.55, 0.85][i % 3] + rng.uniform(-0.05, 0.05)
        score = max(0.0, min(1.0, score))
        jd = f"Synthetic JD {i}: requires {core} and {aux}."
        res = (
            f"Resume {i}: experience with {core} and {aux}."
            if score >= 0.7
            else f"Resume {i}: some {core.split()[0]} and {other_core}."
            if score >= 0.45
            else f"Resume {i}: focused on {other_core}."
        )
        row = _make_pair_row(jd, res, score, source="netsol", label_name="continuous")
        if i < 24:
            netsol_train.append(row)
        else:
            netsol_val.append(row)

    test_binary = [r for r in test_3class if r.label in (0.0, 1.0)]
    return {
        "train_fit": train_fit,
        "val_fit": val_fit,
        "test_3class": test_3class,
        "test_binary": test_binary,
        "netsol_train": netsol_train,
        "netsol_val": netsol_val,
        "stats": {
            "mode": "synthetic",
            "leaked_removed_fit": 0,
            "leaked_removed_netsol": 0,
            "dedup_merged_fit_train": 0,
            "val_jd_count": len({r.jd_hash for r in val_fit}),
            "train_jd_count": len({r.jd_hash for r in train_fit}),
            "jd_overlap_train_val": 0,
            "pair_overlap_train_test": 0,
        },
    }


def _class_balance(rows: list[PairRow]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        key = r.label_name or f"{r.label:.2f}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def build_splits(
    seed: int = 42,
    val_jd_frac: float = 0.15,
    max_train_rows: int | None = None,
    max_test_rows: int | None = None,
    max_netsol_rows: int | None = None,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Build exact v4.0 leak-free dataset splits with SHA-256 test dedup and JD-grouped val."""
    if synthetic:
        splits = _build_synthetic_splits(seed=seed)
    else:
        ds_fit, mode = _load_fit_dataset()
        raw_test_3class: list[PairRow] = []
        for row in ds_fit["test"]:
            parsed = _parse_fit_row(row, mode)
            if not parsed:
                continue
            jd, res, lbl_name = parsed
            raw_test_3class.append(
                _make_pair_row(jd, res, LABEL_TO_SCORE[lbl_name], source="fit_test", label_name=lbl_name)
            )
        if max_test_rows is not None and len(raw_test_3class) > max_test_rows:
            rng_t = random.Random(seed)
            rng_t.shuffle(raw_test_3class)
            raw_test_3class = raw_test_3class[:max_test_rows]

        netsol_train_raw, netsol_val = _load_netsol_records(seed=seed, max_records=max_netsol_rows)

        test_hashes = {r.p_hash for r in raw_test_3class} | {r.p_hash for r in netsol_val}

        leaked_fit = 0
        grouped_train_fit: dict[str, list[PairRow]] = {}
        for row in ds_fit["train"]:
            parsed = _parse_fit_row(row, mode)
            if not parsed:
                continue
            jd, res, lbl_name = parsed
            pr = _make_pair_row(jd, res, LABEL_TO_SCORE[lbl_name], source="fit_train", label_name=lbl_name)
            if pr.p_hash in test_hashes:
                leaked_fit += 1
                continue
            grouped_train_fit.setdefault(pr.p_hash, []).append(pr)

        dedup_fit_rows: list[PairRow] = []
        dedup_merged = 0
        for rows_same in grouped_train_fit.values():
            if len(rows_same) > 1:
                dedup_merged += len(rows_same) - 1
                avg_lbl = sum(x.label for x in rows_same) / len(rows_same)
                lbl_name = min(LABEL_TO_SCORE.items(), key=lambda kv: abs(kv[1] - avg_lbl))[0]
                base = rows_same[0]
                base.label = float(avg_lbl)
                base.label_name = lbl_name
                dedup_fit_rows.append(base)
            else:
                dedup_fit_rows.append(rows_same[0])

        leaked_netsol = 0
        netsol_train_seen: set[str] = set()
        netsol_train: list[PairRow] = []
        for r in netsol_train_raw:
            if r.p_hash in test_hashes or r.p_hash in netsol_train_seen:
                leaked_netsol += 1
                continue
            netsol_train_seen.add(r.p_hash)
            netsol_train.append(r)

        if max_train_rows is not None and len(dedup_fit_rows) > max_train_rows:
            rng_sub = random.Random(seed)
            rng_sub.shuffle(dedup_fit_rows)
            dedup_fit_rows = dedup_fit_rows[:max_train_rows]

        unique_jds = sorted({r.jd_hash for r in dedup_fit_rows})
        rng = random.Random(seed)
        rng.shuffle(unique_jds)
        n_val_jds = max(1, int(round(len(unique_jds) * val_jd_frac)))
        val_jd_set = set(unique_jds[:n_val_jds])

        train_fit = [r for r in dedup_fit_rows if r.jd_hash not in val_jd_set]
        val_fit = [r for r in dedup_fit_rows if r.jd_hash in val_jd_set]
        test_binary = [r for r in raw_test_3class if r.label in (0.0, 1.0)]

        train_hashes = {r.p_hash for r in train_fit} | {r.p_hash for r in netsol_train}
        val_hashes = {r.p_hash for r in val_fit}
        pair_overlap_test = len((train_hashes | val_hashes) & test_hashes)
        jd_overlap_tv = len({r.jd_hash for r in train_fit} & {r.jd_hash for r in val_fit})

        splits = {
            "train_fit": train_fit,
            "val_fit": val_fit,
            "test_3class": raw_test_3class,
            "test_binary": test_binary,
            "netsol_train": netsol_train,
            "netsol_val": netsol_val,
            "stats": {
                "mode": mode,
                "leaked_removed_fit": leaked_fit,
                "leaked_removed_netsol": leaked_netsol,
                "dedup_merged_fit_train": dedup_merged,
                "val_jd_count": len(val_jd_set),
                "train_jd_count": len({r.jd_hash for r in train_fit}),
                "jd_overlap_train_val": jd_overlap_tv,
                "pair_overlap_train_test": pair_overlap_test,
            },
        }

    stats = splits["stats"]
    stats["counts"] = {
        "train_fit": len(splits["train_fit"]),
        "val_fit": len(splits["val_fit"]),
        "test_3class": len(splits["test_3class"]),
        "test_binary": len(splits["test_binary"]),
        "netsol_train": len(splits["netsol_train"]),
        "netsol_val": len(splits["netsol_val"]),
    }
    stats["class_balance"] = {
        "train_fit": _class_balance(splits["train_fit"]),
        "val_fit": _class_balance(splits["val_fit"]),
        "test_3class": _class_balance(splits["test_3class"]),
    }
    _log_step(
        "Splits ready | "
        f"train_fit={len(splits['train_fit'])} ({stats['class_balance']['train_fit']}) | "
        f"val_fit={len(splits['val_fit'])} ({stats['class_balance']['val_fit']}) | "
        f"test_3class={len(splits['test_3class'])} | test_binary={len(splits['test_binary'])} | "
        f"netsol_train={len(splits['netsol_train'])} | netsol_val={len(splits['netsol_val'])} | "
        f"leaked_removed={stats['leaked_removed_fit']}+{stats['leaked_removed_netsol']} | "
        f"jd_overlap_tv={stats['jd_overlap_train_val']} | pair_overlap_test={stats['pair_overlap_train_test']}"
    )
    return splits


# ---------------------------------------------------------------------------
# Exact v4.0 ranking pools, calibration, and 4-suite evaluation metrics
# ---------------------------------------------------------------------------


@dataclass
class RankingPools:
    rand_1v7: list[tuple[int, list[int]]]
    hard_1v15: list[tuple[int, list[int]]]


def build_ranking_pools(rows: list[PairRow], seed: int = 42, max_queries: int = 100) -> RankingPools:
    """Build deterministic v3.0-compatible 1v7 random & 1v15 BM25-hard negative ranking pools."""
    from rank_bm25 import BM25Plus

    pos_indices = [i for i, r in enumerate(rows) if r.label >= 0.99]
    neg_indices = [i for i, r in enumerate(rows) if r.label <= 0.01]
    rng = random.Random(seed)
    rng.shuffle(pos_indices)
    queries = pos_indices[: min(max_queries, len(pos_indices))]

    rand_1v7: list[tuple[int, list[int]]] = []
    for pos_i in queries:
        pos_res_h = rows[pos_i].res_hash
        avail = [ni for ni in neg_indices if rows[ni].res_hash != pos_res_h]
        chosen = rng.sample(avail, min(7, len(avail)))
        rand_1v7.append((pos_i, [pos_i] + chosen))

    neg_by_hash: dict[str, int] = {}
    for ni in neg_indices:
        neg_by_hash.setdefault(rows[ni].res_hash, ni)
    unique_neg_indices = list(neg_by_hash.values())
    neg_corpus = [_tokenize_bm25(rows[ni].res_bi) or ["empty"] for ni in unique_neg_indices]
    bm25 = BM25Plus(neg_corpus) if unique_neg_indices else None

    pos_hashes_by_jd: dict[str, set[str]] = {}
    for r in rows:
        if r.label >= 0.5:
            pos_hashes_by_jd.setdefault(r.jd_hash, set()).add(r.res_hash)

    hard_1v15: list[tuple[int, list[int]]] = []
    if bm25 is not None:
        import numpy as np

        for pos_i in queries:
            q_row = rows[pos_i]
            q_tok = _tokenize_bm25(q_row.jd_bi) or ["empty"]
            scores = np.asarray(bm25.get_scores(q_tok), dtype=np.float32)
            order = np.argsort(-scores)
            forbidden = pos_hashes_by_jd.get(q_row.jd_hash, set()) | {q_row.res_hash}
            hard_negs: list[int] = []
            for ord_idx in order:
                ni = unique_neg_indices[int(ord_idx)]
                if rows[ni].res_hash in forbidden:
                    continue
                hard_negs.append(ni)
                if len(hard_negs) >= 15:
                    break
            hard_1v15.append((pos_i, [pos_i] + hard_negs))

    return RankingPools(rand_1v7=rand_1v7, hard_1v15=hard_1v15)


def _compute_ece(probs, labels, n_bins: int = 10) -> float:
    import numpy as np

    probs_arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    labels_arr = np.asarray(labels, dtype=np.float64)
    if len(probs_arr) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs_arr)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs_arr >= lo) & (probs_arr <= hi if i == n_bins - 1 else probs_arr < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(probs_arr[mask].mean()) - float(labels_arr[mask].mean()))
    return float(ece)


def _fit_platt(scores, labels) -> tuple[float, float]:
    """Fit prob = sigmoid((s + bias) / temperature) matching ResumeIQ online calibration."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    x = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(labels, dtype=np.int32)
    if len(np.unique(y)) < 2 or float(np.std(x)) < 1e-8:
        return 1.0, 0.0
    clf = LogisticRegression(C=10.0, solver="lbfgs")
    clf.fit(x, y)
    coef = float(clf.coef_[0][0])
    intercept = float(clf.intercept_[0])
    if abs(coef) < 1e-6:
        return 1.0, 0.0
    temperature = max(0.05, min(20.0, 1.0 / coef))
    bias = max(-20.0, min(20.0, intercept / coef))
    return float(temperature), float(bias)


def _apply_platt(scores, temperature: float, bias: float):
    import numpy as np

    z = np.clip((np.asarray(scores, dtype=np.float64) + bias) / max(temperature, 1e-6), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _pairwise_ordinal_accuracy(rows: list[PairRow], scores, seed: int = 42) -> dict[str, float]:
    import numpy as np

    scores_arr = np.asarray(scores, dtype=np.float64)
    rng = random.Random(seed)
    by_jd: dict[str, dict[float, list[int]]] = {}
    by_cls: dict[float, list[int]] = {1.0: [], 0.5: [], 0.0: []}
    for i, r in enumerate(rows):
        lbl = 1.0 if r.label >= 0.75 else (0.5 if r.label >= 0.25 else 0.0)
        by_cls[lbl].append(i)
        by_jd.setdefault(r.jd_hash, {}).setdefault(lbl, []).append(i)

    def _pair_acc(hi_lbl: float, lo_lbl: float) -> float:
        wins = 0.0
        total = 0
        for cls_map in by_jd.values():
            hi_list = cls_map.get(hi_lbl, [])
            lo_list = cls_map.get(lo_lbl, [])
            for hi in hi_list:
                for lo in lo_list:
                    if scores_arr[hi] > scores_arr[lo]:
                        wins += 1.0
                    elif scores_arr[hi] == scores_arr[lo]:
                        wins += 0.5
                    total += 1
        if total < 200 and by_cls[hi_lbl] and by_cls[lo_lbl]:
            for _ in range(min(1500, len(by_cls[hi_lbl]) * len(by_cls[lo_lbl]))):
                hi = rng.choice(by_cls[hi_lbl])
                lo = rng.choice(by_cls[lo_lbl])
                if scores_arr[hi] > scores_arr[lo]:
                    wins += 1.0
                elif scores_arr[hi] == scores_arr[lo]:
                    wins += 0.5
                total += 1
        return float(wins / total) if total > 0 else 0.5

    g_vs_p = _pair_acc(1.0, 0.5)
    p_vs_n = _pair_acc(0.5, 0.0)
    g_vs_n = _pair_acc(1.0, 0.0)
    return {
        "pairwise_acc": round((g_vs_p + p_vs_n + g_vs_n) / 3.0, 4),
        "acc_good_gt_pot": round(g_vs_p, 4),
        "acc_pot_gt_no": round(p_vs_n, 4),
        "acc_good_gt_no": round(g_vs_n, 4),
    }


def _safe_corr(fn, x, y) -> float:
    import numpy as np

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 3 or float(np.std(xa)) < 1e-12 or float(np.std(ya)) < 1e-12:
        return 0.0
    val = float(fn(xa, ya).statistic)
    return 0.0 if math.isnan(val) else val


def _score_pool_metrics(pool: list[tuple[int, list[int]]], score_fn) -> dict[str, float]:
    import numpy as np

    ndcg5: list[float] = []
    ndcg10: list[float] = []
    mrrs: list[float] = []
    rec3: list[float] = []
    for pos_i, cand_indices in pool:
        if len(cand_indices) < 2:
            continue
        scores = np.asarray([score_fn(pos_i, ci) for ci in cand_indices], dtype=np.float64)
        order = np.argsort(-scores)
        rank = int(np.where(order == 0)[0][0]) + 1
        mrrs.append(1.0 / rank)
        ndcg5.append(1.0 / math.log2(rank + 1) if rank <= 5 else 0.0)
        ndcg10.append(1.0 / math.log2(rank + 1) if rank <= 10 else 0.0)
        rec3.append(1.0 if rank <= 3 else 0.0)

    return {
        "ndcg5": float(np.mean(ndcg5)) if ndcg5 else 0.0,
        "ndcg10": float(np.mean(ndcg10)) if ndcg10 else 0.0,
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "recall3": float(np.mean(rec3)) if rec3 else 0.0,
    }


def _assemble_metrics(
    rows_3class: list[PairRow],
    scores_3class,
    netsol_rows: list[PairRow],
    netsol_scores,
    pools: RankingPools,
    pool_score_fn,
    temp: float,
    bias: float,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np
    from scipy.stats import kendalltau, pearsonr, spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score

    s3 = np.asarray(scores_3class, dtype=np.float64)
    y3 = np.asarray([r.label for r in rows_3class], dtype=np.float64)

    bin_mask = np.isin(y3, [0.0, 1.0])
    sb = s3[bin_mask]
    yb = y3[bin_mask].astype(np.int32)

    if len(np.unique(yb)) >= 2:
        roc_auc = float(roc_auc_score(yb, sb))
        pr_auc = float(average_precision_score(yb, sb))
        margin = float(sb[yb == 1].mean() - sb[yb == 0].mean())
        probs_b = _apply_platt(sb, temp, bias)
        ece = _compute_ece(probs_b, yb, n_bins=10)
    else:
        roc_auc, pr_auc, margin, ece = 0.5, 0.5, 0.0, 0.0

    ord_spearman = _safe_corr(spearmanr, s3, y3)
    ord_kendall = _safe_corr(kendalltau, s3, y3)
    pw = _pairwise_ordinal_accuracy(rows_3class, s3, seed=seed)

    ns = np.asarray(netsol_scores, dtype=np.float64)
    ny = np.asarray([r.label for r in netsol_rows], dtype=np.float64)
    n_spearman = _safe_corr(spearmanr, ns, ny)
    n_pearson = _safe_corr(pearsonr, ns, ny)
    n_probs = _apply_platt(ns, temp, bias) if len(ns) else ns
    n_mae = float(np.mean(np.abs(n_probs - ny))) if len(ns) else 0.0

    r_rand = _score_pool_metrics(pools.rand_1v7, pool_score_fn)
    r_hard = _score_pool_metrics(pools.hard_1v15, pool_score_fn)

    composite = 0.45 * roc_auc + 0.35 * ord_spearman + 0.20 * r_hard["ndcg5"]

    return {
        "fit_roc_auc": round(roc_auc, 4),
        "fit_pr_auc": round(pr_auc, 4),
        "good_vs_nofit_margin": round(margin, 4),
        "ece": round(ece, 4),
        "ordinal_spearman_rho": round(ord_spearman, 4),
        "ordinal_kendall_tau": round(ord_kendall, 4),
        **pw,
        "netsol_spearman_rho": round(n_spearman, 4),
        "netsol_pearson_r": round(n_pearson, 4),
        "netsol_mae": round(n_mae, 4),
        "hard_ndcg_at_5": round(r_hard["ndcg5"], 4),
        "hard_ndcg_at_10": round(r_hard["ndcg10"], 4),
        "hard_mrr": round(r_hard["mrr"], 4),
        "hard_recall_at_3": round(r_hard["recall3"], 4),
        "ranking_ndcg_at_5": round(r_rand["ndcg5"], 4),
        "ranking_mrr": round(r_rand["mrr"], 4),
        "composite_score": round(composite, 4),
        "calibration_temperature": round(temp, 4),
        "calibration_bias": round(bias, 4),
        "test_binary_pairs": int(bin_mask.sum()),
        "test_3class_pairs": len(rows_3class),
        "netsol_val_pairs": len(netsol_rows),
    }


# ---------------------------------------------------------------------------
# BM25+ hard negative mining (strictly train-only)
# ---------------------------------------------------------------------------


def mine_bm25_hard_negatives(
    train_fit: list[PairRow],
    netsol_train: list[PairRow],
    forbidden_pair_hashes: set[str],
    max_hard_negatives: int = 800,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mine modest BM25+ hard negatives strictly from train_fit + netsol_train."""
    if max_hard_negatives <= 0:
        return []

    import numpy as np
    from rank_bm25 import BM25Plus

    res_map: dict[str, PairRow] = {}
    pos_by_jd: dict[str, list[PairRow]] = {}
    forbidden_by_jd: dict[str, set[str]] = {}
    existing_pairs = {r.p_hash for r in train_fit} | {r.p_hash for r in netsol_train} | forbidden_pair_hashes

    for r in train_fit:
        res_map.setdefault(r.res_hash, r)
        if r.label >= 0.75:
            pos_by_jd.setdefault(r.jd_hash, []).append(r)
            forbidden_by_jd.setdefault(r.jd_hash, set()).add(r.res_hash)
        elif r.label >= 0.25:
            forbidden_by_jd.setdefault(r.jd_hash, set()).add(r.res_hash)

    for r in netsol_train:
        res_map.setdefault(r.res_hash, r)
        if r.label >= 0.74:
            forbidden_by_jd.setdefault(r.jd_hash, set()).add(r.res_hash)

    neg_candidates = [
        r for r in res_map.values() if r.label <= 0.01
    ]
    if not neg_candidates or not pos_by_jd:
        return []

    bm25_corpus = [_tokenize_bm25(r.res_bi) or ["empty"] for r in neg_candidates]
    bm25 = BM25Plus(bm25_corpus)

    rng = random.Random(seed)
    jd_keys = sorted(pos_by_jd.keys())
    rng.shuffle(jd_keys)

    mined: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()
    # Pass 1 takes rank-1 hardest neg per JD; Pass 2 takes rank-2 if budget remains.
    top_orders: dict[str, list[int]] = {}
    for jd_h in jd_keys:
        anchor = pos_by_jd[jd_h][0]
        q_tok = _tokenize_bm25(anchor.jd_bi) or ["empty"]
        scores = np.asarray(bm25.get_scores(q_tok), dtype=np.float32)
        top_orders[jd_h] = [int(i) for i in np.argsort(-scores)[:25]]

    for depth in range(5):
        if len(mined) >= max_hard_negatives:
            break
        for jd_h in jd_keys:
            if len(mined) >= max_hard_negatives:
                break
            anchor = pos_by_jd[jd_h][0]
            forbidden_res = forbidden_by_jd.get(jd_h, set())
            picked = 0
            for cand_idx in top_orders[jd_h]:
                neg_r = neg_candidates[cand_idx]
                if neg_r.res_hash in forbidden_res:
                    continue
                ph = _pair_hash(anchor.jd_raw, neg_r.res_raw)
                if ph in existing_pairs or ph in seen_pairs:
                    continue
                if picked < depth:
                    picked += 1
                    continue
                seen_pairs.add(ph)
                mined.append(
                    {
                        "jd_raw": anchor.jd_raw,
                        "res_raw": neg_r.res_raw,
                        "label": 0.0,
                        "source": "bm25_hard_neg",
                        "p_hash": ph,
                    }
                )
                break

    _log_step(f"Mined {len(mined)} train-only BM25+ hard negatives (cap={max_hard_negatives})")
    return mined


# ---------------------------------------------------------------------------
# Prompt tokenization (always preserves trailing `\n\nFit score:`) & batching
# ---------------------------------------------------------------------------


def _encode_prompt_ids(
    tokenizer,
    jd_raw: str,
    res_raw: str,
    max_length: int,
    prefix_ids: list[int],
    mid_ids: list[int],
    suffix_ids: list[int],
    bos_ids: list[int],
) -> list[int]:
    """Tokenize structured prompt while guaranteeing `Fit score:` is never truncated."""
    full_text = format_qwen_prompt(jd_raw, res_raw)
    full_ids = tokenizer.encode(full_text, add_special_tokens=True)
    if len(full_ids) <= max_length:
        return full_ids

    jd_text = _clean_multiline(jd_raw, 2000)
    res_text = _clean_multiline(res_raw, 2800)
    jd_ids = tokenizer.encode(jd_text, add_special_tokens=False)
    res_ids = tokenizer.encode(res_text, add_special_tokens=False)

    fixed_len = len(bos_ids) + len(prefix_ids) + len(mid_ids) + len(suffix_ids)
    body_budget = max(16, max_length - fixed_len)
    if len(jd_ids) + len(res_ids) > body_budget:
        jd_budget = int(body_budget * 0.45)
        res_budget = body_budget - jd_budget
        if len(jd_ids) < jd_budget:
            res_budget = body_budget - len(jd_ids)
        elif len(res_ids) < res_budget:
            jd_budget = body_budget - len(res_ids)
        jd_ids = jd_ids[:jd_budget]
        res_ids = res_ids[:res_budget]

    return (bos_ids + prefix_ids + jd_ids + mid_ids + res_ids + suffix_ids)[:max_length]


def _get_special_prompt_segments(tokenizer) -> tuple[list[int], list[int], list[int], list[int]]:
    prefix_ids = tokenizer.encode(PROMPT_PREFIX, add_special_tokens=False)
    mid_ids = tokenizer.encode(PROMPT_MID, add_special_tokens=False)
    suffix_ids = tokenizer.encode(PROMPT_SUFFIX, add_special_tokens=False)
    bos_ids = [tokenizer.bos_token_id] if getattr(tokenizer, "bos_token_id", None) is not None else []
    # Check whether tokenizer actually emits BOS on encode(add_special_tokens=True).
    probe = tokenizer.encode("hi", add_special_tokens=True)
    probe_no = tokenizer.encode("hi", add_special_tokens=False)
    if len(probe) == len(probe_no):
        bos_ids = []
    return prefix_ids, mid_ids, suffix_ids, bos_ids


def _pad_id_batch(id_lists: list[list[int]], pad_token_id: int, pad_to_multiple_of: int = 8):
    import torch

    max_len = max(len(x) for x in id_lists)
    if pad_to_multiple_of > 1:
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

    bsz = len(id_lists)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :n] = 1
    return input_ids, attention_mask


def _predict_qwen_logits(
    model,
    tokenizer,
    pairs: list[tuple[str, str]],
    device: str,
    max_length: int = 1024,
    batch_size: int = 8,
):
    """Deduplicated, length-sorted batched inference returning FP32 logits."""
    import numpy as np
    import torch

    if not pairs:
        return np.zeros((0,), dtype=np.float32)

    uniq_map: dict[tuple[str, str], int] = {}
    uniq_pairs: list[tuple[str, str]] = []
    idx_map: list[int] = []
    for p in pairs:
        if p not in uniq_map:
            uniq_map[p] = len(uniq_pairs)
            uniq_pairs.append(p)
        idx_map.append(uniq_map[p])

    prefix_ids, mid_ids, suffix_ids, bos_ids = _get_special_prompt_segments(tokenizer)
    encoded_uniq = [
        _encode_prompt_ids(tokenizer, jd, res, max_length, prefix_ids, mid_ids, suffix_ids, bos_ids)
        for jd, res in uniq_pairs
    ]

    # Sort by length to eliminate padding waste across long/short resumes.
    order = sorted(range(len(encoded_uniq)), key=lambda i: len(encoded_uniq[i]))
    uniq_preds = np.zeros((len(encoded_uniq),), dtype=np.float32)

    model.eval()
    use_amp = device == "cuda"
    pad_id = tokenizer.pad_token_id
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            chunk_idx = order[start : start + batch_size]
            chunk_ids = [encoded_uniq[i] for i in chunk_idx]
            input_ids, attention_mask = _pad_id_batch(chunk_ids, pad_id, pad_to_multiple_of=8)
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)
            vals = logits.float().cpu().numpy()
            for orig_i, v in zip(chunk_idx, vals, strict=True):
                uniq_preds[orig_i] = float(v)

    return np.asarray(uniq_preds[idx_map], dtype=np.float32)


def _quick_val_composite_qwen(
    model,
    tokenizer,
    val_rows: list[PairRow],
    val_pools: RankingPools,
    device: str,
    max_length: int,
    eval_batch_size: int,
) -> dict[str, float]:
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    val_pairs = [(r.jd_raw, r.res_raw) for r in val_rows]
    pk: dict[tuple[int, int], tuple[str, str]] = {}
    for pos_i, cands in val_pools.hard_1v15:
        for ci in cands:
            pk[(pos_i, ci)] = (val_rows[pos_i].jd_raw, val_rows[ci].res_raw)
    keys = list(pk.keys())
    pool_pairs = [pk[k] for k in keys]

    # Single deduplicated call avoids scoring repeated val pairs twice.
    all_logits = _predict_qwen_logits(model, tokenizer, val_pairs + pool_pairs, device, max_length, eval_batch_size)
    n_v = len(val_pairs)
    val_logits = all_logits[:n_v]
    plook = {k: float(v) for k, v in zip(keys, all_logits[n_v:], strict=True)}

    y_val = np.asarray([r.label for r in val_rows], dtype=np.float64)
    bmask = np.isin(y_val, [0.0, 1.0])
    roc = float(roc_auc_score(y_val[bmask], val_logits[bmask])) if len(np.unique(y_val[bmask])) >= 2 else 0.5
    rho = _safe_corr(spearmanr, val_logits, y_val)
    r_hard = _score_pool_metrics(val_pools.hard_1v15, lambda p, c: plook[(p, c)])
    comp = 0.45 * roc + 0.35 * rho + 0.20 * r_hard["ndcg5"]
    return {
        "val_roc_auc": round(roc, 4),
        "val_ordinal_spearman": round(rho, 4),
        "val_hard_ndcg5": round(r_hard["ndcg5"], 4),
        "val_composite": round(comp, 4),
    }


def evaluate_qwen_full(
    model,
    tokenizer,
    train_fit: list[PairRow],
    val_rows: list[PairRow],
    test_3class: list[PairRow],
    netsol_val: list[PairRow],
    test_pools: RankingPools,
    val_pools: RankingPools,
    device: str,
    max_length: int,
    eval_batch_size: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Run standardized 4-suite evaluation and collect train/val/test/netsol logits."""
    import numpy as np

    val_pairs = [(r.jd_raw, r.res_raw) for r in val_rows]
    test_pairs = [(r.jd_raw, r.res_raw) for r in test_3class]
    netsol_pairs = [(r.jd_raw, r.res_raw) for r in netsol_val]
    train_pairs = [(r.jd_raw, r.res_raw) for r in train_fit]

    test_pool_keys: dict[tuple[int, int], tuple[str, str]] = {}
    for pos_i, cands in test_pools.rand_1v7 + test_pools.hard_1v15:
        for ci in cands:
            test_pool_keys[(pos_i, ci)] = (test_3class[pos_i].jd_raw, test_3class[ci].res_raw)
    tp_keys = list(test_pool_keys.keys())
    tp_pairs = [test_pool_keys[k] for k in tp_keys]

    val_pool_keys: dict[tuple[int, int], tuple[str, str]] = {}
    for pos_i, cands in val_pools.hard_1v15:
        for ci in cands:
            val_pool_keys[(pos_i, ci)] = (val_rows[pos_i].jd_raw, val_rows[ci].res_raw)
    vp_keys = list(val_pool_keys.keys())
    vp_pairs = [val_pool_keys[k] for k in vp_keys]

    _log_step(
        f"Running full 4-suite eval + train logits | val={len(val_pairs)} test={len(test_pairs)} "
        f"netsol={len(netsol_pairs)} train={len(train_pairs)} test_pool_pairs={len(tp_pairs)} val_pool_pairs={len(vp_pairs)}"
    )
    all_pairs = val_pairs + test_pairs + netsol_pairs + tp_pairs + vp_pairs
    all_logits = _predict_qwen_logits(model, tokenizer, all_pairs, device, max_length, eval_batch_size)

    o0 = len(val_pairs)
    o1 = o0 + len(test_pairs)
    o2 = o1 + len(netsol_pairs)
    o3 = o2 + len(tp_pairs)

    val_logits = all_logits[:o0]
    test_logits = all_logits[o0:o1]
    netsol_logits = all_logits[o1:o2]
    tp_lookup = {k: float(v) for k, v in zip(tp_keys, all_logits[o2:o3], strict=True)}
    vp_lookup = {k: float(v) for k, v in zip(vp_keys, all_logits[o3:], strict=True)}

    # Fit Platt calibration strictly on held-out val_fit binary rows
    v_bin = np.array([r.label in (0.0, 1.0) for r in val_rows])
    temp, bias = _fit_platt(val_logits[v_bin], [int(r.label) for r in val_rows if r.label in (0.0, 1.0)])

    test_metrics = _assemble_metrics(
        test_3class,
        test_logits,
        netsol_val,
        netsol_logits,
        test_pools,
        lambda p, c: tp_lookup[(p, c)],
        temp,
        bias,
        seed=seed,
    )
    val_metrics = _assemble_metrics(
        val_rows,
        val_logits,
        netsol_val[: min(30, len(netsol_val))],
        netsol_logits[: min(30, len(netsol_val))],
        RankingPools(rand_1v7=val_pools.hard_1v15, hard_1v15=val_pools.hard_1v15),
        lambda p, c: vp_lookup[(p, c)],
        temp,
        bias,
        seed=seed,
    )

    _log_step(f"Scoring train_fit ({len(train_pairs)} rows) for stacking/meta-ranker logits...")
    train_logits = _predict_qwen_logits(model, tokenizer, train_pairs, device, max_length, eval_batch_size)

    return {
        "test": test_metrics,
        "val": val_metrics,
        "temperature": temp,
        "bias": bias,
        "val_logits": val_logits,
        "test_logits": test_logits,
        "netsol_logits": netsol_logits,
        "train_logits": train_logits,
    }


# ---------------------------------------------------------------------------
# Model setup & QLoRA training loop
# ---------------------------------------------------------------------------


def _load_qwen_qlora(model_name: str, device: str, lora_r: int, lora_alpha: int, lora_dropout: float):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    _log_step(f"Loading tokenizer & model: {model_name} (device={device})")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        # Pin explicitly to GPU 0 so Accelerate does not shard across 2xT4 and break manual loop.
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=torch.float16,
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            torch_dtype=torch.float32,
        ).to(device)

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    if device == "cuda":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)

    # Confirm LoRA + `score` classification head are trainable.
    score_trainable = 0
    trainable_params = 0
    total_params = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if "score" in name and not param.requires_grad:
            param.requires_grad = True
        if param.requires_grad:
            trainable_params += param.numel()
            if "score" in name:
                score_trainable += param.numel()

    pct = 100.0 * trainable_params / max(1, total_params)
    _log_step(
        f"PEFT QLoRA ready | trainable={trainable_params:,} / {total_params:,} ({pct:.3f}%) | "
        f"score_head_trainable={score_trainable:,}"
    )
    return model, tokenizer, {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(pct, 4),
        "score_head_trainable": score_trainable,
    }


def _build_optimizer(model, lr: float, weight_decay: float, device: str):
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    if device == "cuda":
        try:
            import bitsandbytes as bnb

            _log_step("Using optimizer: bitsandbytes PagedAdamW8bit")
            return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception as exc:
            _log_step(f"PagedAdamW8bit unavailable ({exc}); falling back to torch.optim.AdamW")
    else:
        _log_step("Using optimizer: torch.optim.AdamW (CPU mode)")
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _train_qwen(
    model,
    tokenizer,
    train_items: list[dict[str, Any]],
    val_rows: list[PairRow],
    val_pools: RankingPools,
    adapter_dir: Path,
    device: str,
    epochs: int,
    lr: float,
    batch_size: int,
    eval_batch_size: int,
    grad_accum: int,
    max_length: int,
    label_smoothing: float,
    ranknet_weight: float,
    weight_decay: float,
    seed: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import get_cosine_schedule_with_warmup

    _set_seed(seed)
    prefix_ids, mid_ids, suffix_ids, bos_ids = _get_special_prompt_segments(tokenizer)
    pad_id = tokenizer.pad_token_id

    _log_step(f"Pre-tokenizing {len(train_items)} training prompts (max_length={max_length})...")
    tok_items: list[dict[str, Any]] = []
    lengths: list[int] = []
    for item in train_items:
        ids = _encode_prompt_ids(
            tokenizer, item["jd_raw"], item["res_raw"], max_length, prefix_ids, mid_ids, suffix_ids, bos_ids
        )
        tok_items.append(
            {
                "input_ids": ids,
                "label": float(item["label"]),
                "weight": float(item.get("weight", 1.0)),
            }
        )
        lengths.append(len(ids))

    avg_len = sum(lengths) / max(1, len(lengths))
    p95_len = sorted(lengths)[int(0.95 * (len(lengths) - 1))] if lengths else 0
    _log_step(f"Token length stats | avg={avg_len:.1f} | p95={p95_len} | max={max(lengths) if lengths else 0}")

    class _TokDS(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.items[idx]

    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        input_ids, attention_mask = _pad_id_batch([b["input_ids"] for b in batch], pad_id, pad_to_multiple_of=8)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
            "weights": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
        }

    loader = DataLoader(_TokDS(tok_items), batch_size=batch_size, shuffle=True, collate_fn=_collate, num_workers=0)
    optimizer = _build_optimizer(model, lr=lr, weight_decay=weight_decay, device=device)
    total_steps = max(1, (len(loader) * epochs + grad_accum - 1) // grad_accum)
    warmup_steps = max(1, int(total_steps * 0.10))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1e9
    best_info: dict[str, Any] = {}
    best_trainable_state: dict[str, torch.Tensor] = {}
    history: list[dict[str, Any]] = []
    log_every = max(1, len(loader) // 6)

    _log_step(
        f"Training Qwen QLoRA | items={len(tok_items)} | epochs={epochs} | "
        f"bs={batch_size}x{grad_accum} (eff={batch_size * grad_accum}) | "
        f"opt_steps={total_steps} | warmup={warmup_steps} | lr={lr}"
    )

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_bce = 0.0
        running_rn = 0.0
        n_batches = 0

        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            weights = batch["weights"].to(device, non_blocking=True)

            # Label smoothing mapped onto [0, 1] preserves midpoint 0.5 and continuous ordering.
            smooth_labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)

            # Cast strictly to FP32 before loss to prevent FP16 overflow.
            logits_f32 = logits.float()
            bce_raw = F.binary_cross_entropy_with_logits(logits_f32, smooth_labels, reduction="none")
            bce_loss = (bce_raw * weights).sum() / weights.sum().clamp_min(1e-6)

            pair_loss = logits_f32.new_tensor(0.0)
            if ranknet_weight > 0.0 and logits_f32.numel() >= 2:
                diff_y = labels.unsqueeze(1) - labels.unsqueeze(0)
                mask = diff_y > 0.15
                if mask.any():
                    diff_l = logits_f32.unsqueeze(1) - logits_f32.unsqueeze(0)
                    pair_w = torch.sqrt((weights.unsqueeze(1) * weights.unsqueeze(0)).clamp_min(1e-6))
                    rn = F.softplus(-diff_l[mask]) * diff_y[mask] * pair_w[mask]
                    pair_loss = rn.sum() / pair_w[mask].sum().clamp_min(1e-6)

            loss = bce_loss + ranknet_weight * pair_loss
            loss_scaled = loss / grad_accum

            scaler.scale(loss_scaled).backward()
            running_loss += float(loss.detach().cpu().item())
            running_bce += float(bce_loss.detach().cpu().item())
            running_rn += float(pair_loss.detach().cpu().item())
            n_batches += 1

            if step % grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % log_every == 0 or step == len(loader):
                cur_lr = scheduler.get_last_lr()[0]
                _log_step(
                    f"epoch {epoch}/{epochs} | step {step}/{len(loader)} | "
                    f"loss={running_loss / n_batches:.4f} (bce={running_bce / n_batches:.4f}, "
                    f"rn={running_rn / n_batches:.4f}) | lr={cur_lr:.2e}"
                )

        train_secs = round(time.time() - ep_start, 1)
        val_stat = _quick_val_composite_qwen(
            model, tokenizer, val_rows, val_pools, device, max_length, eval_batch_size
        )
        ep_info = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            "train_bce": round(running_bce / max(1, n_batches), 4),
            "train_ranknet": round(running_rn / max(1, n_batches), 4),
            "train_seconds": train_secs,
            **val_stat,
        }
        history.append(ep_info)
        _log_resources(f"epoch {epoch}/{epochs} done | {ep_info}")

        if val_stat["val_composite"] >= best_score:
            best_score = val_stat["val_composite"]
            best_info = ep_info
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            # Keep trainable adapter + score head on CPU RAM for exact zero-overhead restore.
            best_trainable_state = {
                name: param.detach().cpu().clone()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
            _log_step(f"New best LoRA adapter saved -> {adapter_dir} (val_composite={best_score:.4f})")

    if best_trainable_state and best_info.get("epoch") != epochs:
        _log_step(f"Restoring best epoch {best_info.get('epoch')} trainable weights for final eval...")
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in best_trainable_state:
                    param.copy_(best_trainable_state[name].to(param.device, dtype=param.dtype))

    del best_trainable_state, optimizer, scheduler, scaler
    _clear_cuda()
    return {"best_epoch": best_info, "history": history}


def _parse_args() -> argparse.Namespace:
    default_out = "/kaggle/working" if os.path.exists("/kaggle/working") else "training/kaggle_v4_1_qwen_output"
    parser = argparse.ArgumentParser(description="ResumeIQ v4.1 Qwen2.5-3B QLoRA Sequence Reranker")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-root", type=Path, default=Path(default_out))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--ranknet-weight", type=float, default=0.25)
    parser.add_argument("--hard-neg-max", type=int, default=800)
    parser.add_argument("--hard-neg-weight", type=float, default=0.5)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument("--max-netsol-rows", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--skip-pip", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.smoke_test:
        args.epochs = min(args.epochs, 1)
        args.max_train_rows = args.max_train_rows or 60
        args.max_test_rows = args.max_test_rows or 30
        args.max_netsol_rows = args.max_netsol_rows or 24
        args.hard_neg_max = min(args.hard_neg_max, 12)
        args.max_length = min(args.max_length, 384)
        args.eval_batch_size = min(args.eval_batch_size, 4)

    _ensure_dependencies(skip_install=args.skip_pip)
    _set_seed(args.seed)

    import numpy as np
    import torch

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device = "cuda" if gpu_count > 0 else "cpu"
    args.output_root.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output_root / "qwen3b_reranker_adapter"
    preds_path = args.output_root / "qwen_preds.npz"
    metrics_path = args.output_root / "qwen_v4_1_metrics.json"

    _log_resources(f"Startup | device={device} | gpu_count={gpu_count} | out={args.output_root}")

    # 1. Exact v4.0 leak-free dataset splits & ranking pools
    splits = build_splits(
        seed=args.seed,
        val_jd_frac=0.15,
        max_train_rows=args.max_train_rows,
        max_test_rows=args.max_test_rows,
        max_netsol_rows=args.max_netsol_rows,
        synthetic=args.synthetic,
    )
    train_fit: list[PairRow] = splits["train_fit"]
    val_fit: list[PairRow] = splits["val_fit"]
    test_3class: list[PairRow] = splits["test_3class"]
    netsol_train: list[PairRow] = splits["netsol_train"]
    netsol_val: list[PairRow] = splits["netsol_val"]

    max_q = 100 if not args.smoke_test else 15
    test_pools = build_ranking_pools(test_3class, seed=args.seed, max_queries=max_q)
    val_pools = build_ranking_pools(val_fit, seed=args.seed + 7, max_queries=min(60, max_q))
    _log_step(f"Ranking pools built | test_1v7={len(test_pools.rand_1v7)} | test_1v15_hard={len(test_pools.hard_1v15)}")

    # 2. Training mix: all train_fit + netsol_train + capped BM25+ hard negatives
    forbidden_hashes = {r.p_hash for r in val_fit} | {r.p_hash for r in test_3class} | {r.p_hash for r in netsol_val}
    hard_negs = mine_bm25_hard_negatives(
        train_fit=train_fit,
        netsol_train=netsol_train,
        forbidden_pair_hashes=forbidden_hashes,
        max_hard_negatives=args.hard_neg_max,
        seed=args.seed,
    )

    train_items: list[dict[str, Any]] = []
    for r in train_fit:
        train_items.append({"jd_raw": r.jd_raw, "res_raw": r.res_raw, "label": r.label, "weight": 1.0, "source": r.source})
    for r in netsol_train:
        train_items.append({"jd_raw": r.jd_raw, "res_raw": r.res_raw, "label": r.label, "weight": 1.0, "source": r.source})
    for hn in hard_negs:
        train_items.append(
            {
                "jd_raw": hn["jd_raw"],
                "res_raw": hn["res_raw"],
                "label": 0.0,
                "weight": args.hard_neg_weight,
                "source": hn["source"],
            }
        )
    _log_step(
        f"Training mix | train_fit={len(train_fit)} + netsol_train={len(netsol_train)} + "
        f"bm25_hard_neg={len(hard_negs)} (w={args.hard_neg_weight}) = {len(train_items)} total"
    )

    # 3. Load Qwen2.5-3B-Instruct 4-bit QLoRA & train
    model, tokenizer, peft_stats = _load_qwen_qlora(
        model_name=args.model_name,
        device=device,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    train_res = _train_qwen(
        model=model,
        tokenizer=tokenizer,
        train_items=train_items,
        val_rows=val_fit,
        val_pools=val_pools,
        adapter_dir=adapter_dir,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        label_smoothing=args.label_smoothing,
        ranknet_weight=args.ranknet_weight,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    # 4. Final 4-suite evaluation & prediction dump
    eval_res = evaluate_qwen_full(
        model=model,
        tokenizer=tokenizer,
        train_fit=train_fit,
        val_rows=val_fit,
        test_3class=test_3class,
        netsol_val=netsol_val,
        test_pools=test_pools,
        val_pools=val_pools,
        device=device,
        max_length=args.max_length,
        eval_batch_size=args.eval_batch_size,
        seed=args.seed,
    )

    np.savez_compressed(
        preds_path,
        val_logits=np.asarray(eval_res["val_logits"], dtype=np.float32),
        test_logits=np.asarray(eval_res["test_logits"], dtype=np.float32),
        netsol_logits=np.asarray(eval_res["netsol_logits"], dtype=np.float32),
        train_logits=np.asarray(eval_res["train_logits"], dtype=np.float32),
        val_labels=np.asarray([r.label for r in val_fit], dtype=np.float32),
        test_labels=np.asarray([r.label for r in test_3class], dtype=np.float32),
        netsol_labels=np.asarray([r.label for r in netsol_val], dtype=np.float32),
        val_jd_hashes=np.asarray([r.jd_hash for r in val_fit], dtype=str),
        test_jd_hashes=np.asarray([r.jd_hash for r in test_3class], dtype=str),
    )

    runtime_seconds = round(time.time() - _START_TIME, 2)
    test_comp = float(eval_res["test"]["composite_score"])
    metrics_payload = {
        "pipeline_version": "v4.1-phase3-qwen3b-qlora",
        "model_name": args.model_name,
        "test_metrics": eval_res["test"],
        "val_metrics": eval_res["val"],
        "calibration": {
            "temperature": round(float(eval_res["temperature"]), 4),
            "bias": round(float(eval_res["bias"]), 4),
        },
        "best_epoch": train_res["best_epoch"],
        "epoch_history": train_res["history"],
        "split_stats": splits["stats"],
        "hard_negatives_added": len(hard_negs),
        "runtime_seconds": runtime_seconds,
        "peft_stats": peft_stats,
        "v4_0_comparison": {
            "v4_0_composite_score": V4_0_BASELINE_COMPOSITE,
            "qwen_v4_1_composite_score": round(test_comp, 4),
            "delta": round(test_comp - V4_0_BASELINE_COMPOSITE, 4),
        },
        "config": {
            "seed": args.seed,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "max_length": args.max_length,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "label_smoothing": args.label_smoothing,
            "ranknet_weight": args.ranknet_weight,
            "hard_neg_max": args.hard_neg_max,
            "hard_neg_weight": args.hard_neg_weight,
            "smoke_test": args.smoke_test,
            "synthetic": args.synthetic,
            "device": device,
        },
        "artifacts": {
            "adapter_dir": str(adapter_dir),
            "preds_npz": str(preds_path),
            "metrics_json": str(metrics_path),
        },
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _log_step(f"Saved adapter -> {adapter_dir}")
    _log_step(f"Saved predictions -> {preds_path}")
    _log_step(f"Saved metrics -> {metrics_path}")
    _log_step(
        f"DONE in {runtime_seconds / 60:.1f} min | "
        f"test_roc_auc={eval_res['test']['fit_roc_auc']:.4f} | "
        f"ord_rho={eval_res['test']['ordinal_spearman_rho']:.4f} | "
        f"netsol_rho={eval_res['test']['netsol_spearman_rho']:.4f} | "
        f"hard_ndcg5={eval_res['test']['hard_ndcg_at_5']:.4f} | "
        f"composite={test_comp:.4f} (vs v4.0 {V4_0_BASELINE_COMPOSITE:.4f}, delta={test_comp - V4_0_BASELINE_COMPOSITE:+.4f})"
    )


if __name__ == "__main__":
    main()
