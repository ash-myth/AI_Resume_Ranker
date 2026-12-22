"""ResumeIQ v4.0 self-contained Kaggle 2xT4 distillation, training, and evaluation pipeline.

Stages:
  1. Leak-free multi-domain dataset loading (3-class fit + netsol continuous) with SHA-256
     exact-pair test deduplication and JD-grouped validation split.
  2. Standardized 4-suite evaluation (Binary Fit, 3-Class Ordinal, Netsol Continuous,
     1v15 BM25 Hard-Negative Ranking + v3.0-compatible 1v7 random ranking).
  3. Hard-negative mining (same-JD No/Potential + BM25+ lexical + dense ANCE).
  4. Stage-2 Cross-Encoder Teacher (`BAAI/bge-reranker-base` -> `resumeiq-reranker-v1`)
     with graded BCE + batch-wise RankNet pairwise loss and best-epoch checkpointing.
  5. Teacher soft-logit scoring for triplets, train pairs, and held-out val pairs.
  6. Stage-3a Bi-Encoder v2 (`BAAI/bge-small-en-v1.5` -> `resumeiq-bge-small-v2`):
     Pass 1 MNRL + hard negatives + clause triplets (torchrun DDP with single-GPU fallback);
     Pass 2 CoSENT + scale-matched teacher MarginMSE distillation.
  7. Stage-3b CPU Cross-Encoder Student (`cross-encoder/ms-marco-MiniLM-L-6-v2` ->
     `resumeiq-minilm-reranker-v1`) distilled from teacher soft logits.
  8. Stage-4 Out-of-fold Meta-Ranker calibration & comparison -> `meta_ranker_weights.json`
     and full `eval_v4_metrics.json`.
"""

from __future__ import annotations

import argparse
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
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LABEL_TO_SCORE = {"Good Fit": 1.0, "Potential Fit": 0.5, "No Fit": 0.0}
_START_TIME = time.time()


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


def _ensure_dependencies(skip_install: bool = False) -> None:
    if skip_install:
        return

    required = [
        ("sentence_transformers", "sentence-transformers>=3.3.0"),
        ("datasets", "datasets>=2.18.0"),
        ("accelerate", "accelerate>=0.30.0"),
        ("rank_bm25", "rank-bm25>=0.2.2"),
        ("sklearn", "scikit-learn>=1.4.0"),
        ("scipy", "scipy"),
        ("huggingface_hub", "huggingface-hub"),
    ]
    missing: list[str] = []
    for mod, pkg in required:
        try:
            imported = __import__(mod)
            if mod == "sentence_transformers":
                major = int(str(getattr(imported, "__version__", "0")).split(".")[0])
                if major < 3:
                    missing.append(pkg)
        except Exception:
            missing.append(pkg)

    if missing:
        _log_step(f"Installing missing dependencies: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

    # Optional LightGBM for Stage-4 meta-ranker comparison
    try:
        import lightgbm  # noqa: F401
    except Exception:
        try:
            _log_step("Attempting optional install: lightgbm")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm"])
        except Exception as exc:
            _log_step(f"Optional lightgbm unavailable ({exc}); will skip LGBMRanker gracefully.")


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


def _norm_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _text_hash(text: str) -> str:
    return hashlib.sha256(_norm_for_hash(text).encode("utf-8", errors="ignore")).hexdigest()


def _pair_hash(jd: str, res: str) -> str:
    key = f"{_norm_for_hash(jd)}|||{_norm_for_hash(res)}"
    return hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()


def _clean_text(text: str, max_chars: int = 1600) -> str:
    return re.sub(r"\s+", " ", text or "").strip()[:max_chars]


_JD_SIGNAL_RE = re.compile(
    r"(require|qualif|responsib|skill|experience|must\s+have|proficien|tech\s*stack|"
    r"preferred|education|degree|python|java|sql|aws|cloud|machine\s+learning|"
    r"years\s+of|familiar|knowledge|strong|design|build|develop|manage|lead|analy)",
    re.I,
)
_RES_SECTION_RE = re.compile(
    r"^\s*(experience|work\s+experience|employment|skills|technical\s+skills|"
    r"projects|key\s+projects|summary|education|certifications|highlights)\b",
    re.I,
)


def _pack_jd(text: str, max_chars: int = 1150) -> str:
    """Pack JD so core requirements and skills survive the 512-token Cross-Encoder window."""
    raw = (text or "").strip()
    if len(raw) <= max_chars:
        return _clean_text(raw, max_chars)

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in re.split(r"[\n\r]+", raw) if ln.strip()]
    intro: list[str] = []
    signal_lines: list[str] = []
    for i, ln in enumerate(lines):
        if i < 3 and len(" ".join(intro)) < 260:
            intro.append(ln)
        elif _JD_SIGNAL_RE.search(ln):
            signal_lines.append(ln)

    packed = " ".join(intro)
    if signal_lines:
        packed = f"{packed} | {' '.join(signal_lines)}".strip(" |")
    if len(packed) < int(max_chars * 0.65):
        packed = _clean_text(raw, max_chars)
    return _clean_text(packed, max_chars)


def _pack_resume(text: str, max_chars: int = 1550) -> str:
    """Pack resume prioritizing header, skills, experience, and projects."""
    raw = (text or "").strip()
    if len(raw) <= max_chars:
        return _clean_text(raw, max_chars)

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in re.split(r"[\n\r]+", raw) if ln.strip()]
    header = lines[:3]
    sections: dict[str, list[str]] = {"experience": [], "skills": [], "projects": [], "other": []}
    cur = "other"
    for ln in lines[3:]:
        m = _RES_SECTION_RE.match(ln)
        if m:
            hdr = m.group(1).lower()
            if "skill" in hdr:
                cur = "skills"
            elif "project" in hdr:
                cur = "projects"
            elif "exp" in hdr or "employ" in hdr:
                cur = "experience"
            else:
                cur = "other"
        sections[cur].append(ln)

    parts = list(header)
    for sec, budget in (("skills", 320), ("experience", 750), ("projects", 360), ("other", 200)):
        if sections[sec]:
            joined = " ".join(sections[sec])[:budget]
            parts.append(joined)
    packed = _clean_text(" | ".join(parts), max_chars)
    if len(packed) < int(max_chars * 0.55):
        return _clean_text(raw, max_chars)
    return packed


def _extract_clauses(text: str, min_len: int = 25, max_len: int = 260) -> list[str]:
    clauses = []
    for ln in re.split(r"[\n\r]+|(?<=[.!?])\s+", text or ""):
        c = re.sub(r"\s+", " ", ln).strip("-*• \t")
        if min_len <= len(c) <= max_len:
            clauses.append(c)
    return clauses


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]{2,}", (text or "").lower())


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


@dataclass
class PairRow:
    jd_raw: str
    res_raw: str
    jd_bi: str
    res_bi: str
    jd_ce: str
    res_ce: str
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
        jd_ce=_pack_jd(jd, 1150),
        res_ce=_pack_resume(res, 1550),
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

        # Filter exact duplicates of ANY test row from train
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
                # Snap to nearest class name purely for logging balance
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

        # JD-grouped validation split strictly disjoint from train JDs
        unique_jds = sorted({r.jd_hash for r in dedup_fit_rows})
        rng = random.Random(seed)
        rng.shuffle(unique_jds)
        n_val_jds = max(1, int(round(len(unique_jds) * val_jd_frac)))
        val_jd_set = set(unique_jds[:n_val_jds])

        train_fit = [r for r in dedup_fit_rows if r.jd_hash not in val_jd_set]
        val_fit = [r for r in dedup_fit_rows if r.jd_hash in val_jd_set]
        test_binary = [r for r in raw_test_3class if r.label in (0.0, 1.0)]

        # Also check overlap strictly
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


@dataclass
class RankingPools:
    rand_1v7: list[tuple[int, list[int]]]  # (pos_row_idx, [pos_row_idx, neg_row_idx1..7])
    hard_1v15: list[tuple[int, list[int]]]  # (pos_row_idx, [pos_row_idx, hard_neg_row_idx1..15])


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

    # Deduplicate negative resumes by hash for clean BM25 hard-negative pool
    neg_by_hash: dict[str, int] = {}
    for ni in neg_indices:
        neg_by_hash.setdefault(rows[ni].res_hash, ni)
    unique_neg_indices = list(neg_by_hash.values())
    neg_corpus = [_tokenize_bm25(rows[ni].res_bi) or ["empty"] for ni in unique_neg_indices]
    bm25 = BM25Plus(neg_corpus) if unique_neg_indices else None

    # Track positive resumes per JD so a positive resume is never picked as its own hard neg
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
        # Prefer same-JD ordered pairs first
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
        # Supplement with deterministic global sampled pairs if same-JD count is small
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


def _encode_unique_bi(model, texts: list[str], batch_size: int = 64):
    import numpy as np

    uniq_map: dict[str, int] = {}
    uniq_texts: list[str] = []
    idx_list: list[int] = []
    for t in texts:
        if t not in uniq_map:
            uniq_map[t] = len(uniq_texts)
            uniq_texts.append(t)
        idx_list.append(uniq_map[t])
    vecs = model.encode(
        uniq_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vecs[idx_list], dtype=np.float32)


def evaluate_bi_encoder(
    model,
    val_rows: list[PairRow],
    test_3class: list[PairRow],
    netsol_val: list[PairRow],
    test_pools: RankingPools,
    val_pools: RankingPools | None = None,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np

    # Fit Platt calibration strictly on held-out val binary rows
    val_q = _encode_unique_bi(model, [f"{BGE_QUERY_PREFIX}{r.jd_bi}" for r in val_rows], batch_size=batch_size)
    val_d = _encode_unique_bi(model, [r.res_bi for r in val_rows], batch_size=batch_size)
    val_sims = np.sum(val_q * val_d, axis=1)
    v_bin = np.array([r.label in (0.0, 1.0) for r in val_rows])
    temp, bias = _fit_platt(val_sims[v_bin], [int(r.label) for r in val_rows if r.label in (0.0, 1.0)])

    test_q = _encode_unique_bi(model, [f"{BGE_QUERY_PREFIX}{r.jd_bi}" for r in test_3class], batch_size=batch_size)
    test_d = _encode_unique_bi(model, [r.res_bi for r in test_3class], batch_size=batch_size)
    test_sims = np.sum(test_q * test_d, axis=1)

    n_q = _encode_unique_bi(model, [f"{BGE_QUERY_PREFIX}{r.jd_bi}" for r in netsol_val], batch_size=batch_size)
    n_d = _encode_unique_bi(model, [r.res_bi for r in netsol_val], batch_size=batch_size)
    n_sims = np.sum(n_q * n_d, axis=1)

    def _pool_score(pos_i: int, cand_i: int) -> float:
        return float(np.dot(test_q[pos_i], test_d[cand_i]))

    test_metrics = _assemble_metrics(
        test_3class, test_sims, netsol_val, n_sims, test_pools, _pool_score, temp, bias, seed=seed
    )
    val_metrics: dict[str, Any] = {}
    if val_pools is not None:
        val_metrics = _assemble_metrics(
            val_rows,
            val_sims,
            netsol_val[: min(30, len(netsol_val))],
            n_sims[: min(30, len(netsol_val))],
            val_pools,
            lambda p, c: float(np.dot(val_q[p], val_d[c])),
            temp,
            bias,
            seed=seed,
        )
    return {
        "test": test_metrics,
        "val": val_metrics,
        "val_scores": val_sims,
        "test_scores": test_sims,
        "netsol_scores": n_sims,
    }


def _predict_ce_logits(
    model,
    tokenizer,
    pairs: list[tuple[str, str]],
    device: str,
    max_length: int = 512,
    batch_size: int = 32,
):
    import numpy as np
    import torch

    if not pairs:
        return np.zeros((0,), dtype=np.float32)

    # Deduplicate exact pairs so repeated pool items are scored only once
    uniq_map: dict[tuple[str, str], int] = {}
    uniq_pairs: list[tuple[str, str]] = []
    idx_map: list[int] = []
    for p in pairs:
        if p not in uniq_map:
            uniq_map[p] = len(uniq_pairs)
            uniq_pairs.append(p)
        idx_map.append(uniq_map[p])

    model.eval()
    preds: list[np.ndarray] = []
    use_amp = device == "cuda"
    with torch.no_grad():
        for start in range(0, len(uniq_pairs), batch_size):
            chunk = uniq_pairs[start : start + batch_size]
            enc = tokenizer(
                [p[0] for p in chunk],
                [p[1] for p in chunk],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**enc).logits.squeeze(-1)
            else:
                logits = model(**enc).logits.squeeze(-1)
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
            preds.append(logits.float().cpu().numpy())

    uniq_arr = np.concatenate(preds, axis=0)
    return np.asarray(uniq_arr[idx_map], dtype=np.float32)


def evaluate_cross_encoder(
    model,
    tokenizer,
    val_rows: list[PairRow],
    test_3class: list[PairRow],
    netsol_val: list[PairRow],
    test_pools: RankingPools,
    val_pools: RankingPools | None = None,
    device: str = "cuda",
    max_length: int = 512,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np

    val_pairs = [(r.jd_ce, r.res_ce) for r in val_rows]
    val_logits = _predict_ce_logits(model, tokenizer, val_pairs, device, max_length, batch_size)
    v_bin = np.array([r.label in (0.0, 1.0) for r in val_rows])
    temp, bias = _fit_platt(val_logits[v_bin], [int(r.label) for r in val_rows if r.label in (0.0, 1.0)])

    test_pairs = [(r.jd_ce, r.res_ce) for r in test_3class]
    netsol_pairs = [(r.jd_ce, r.res_ce) for r in netsol_val]

    # Collect unique ranking pool pairs for batched inference
    pool_pair_keys: dict[tuple[int, int], tuple[str, str]] = {}
    for pos_i, cands in test_pools.rand_1v7 + test_pools.hard_1v15:
        for ci in cands:
            pool_pair_keys[(pos_i, ci)] = (test_3class[pos_i].jd_ce, test_3class[ci].res_ce)
    pool_keys_list = list(pool_pair_keys.keys())
    pool_pairs_list = [pool_pair_keys[k] for k in pool_keys_list]

    all_pairs = test_pairs + netsol_pairs + pool_pairs_list
    all_logits = _predict_ce_logits(model, tokenizer, all_pairs, device, max_length, batch_size)
    n_t = len(test_pairs)
    n_n = len(netsol_pairs)
    test_logits = all_logits[:n_t]
    netsol_logits = all_logits[n_t : n_t + n_n]
    pool_logits = all_logits[n_t + n_n :]
    pool_lookup = {k: float(v) for k, v in zip(pool_keys_list, pool_logits, strict=False)}

    test_metrics = _assemble_metrics(
        test_3class,
        test_logits,
        netsol_val,
        netsol_logits,
        test_pools,
        lambda p, c: pool_lookup[(p, c)],
        temp,
        bias,
        seed=seed,
    )

    val_metrics: dict[str, Any] = {}
    if val_pools is not None:
        val_pool_keys: dict[tuple[int, int], tuple[str, str]] = {}
        for pos_i, cands in val_pools.hard_1v15:
            for ci in cands:
                val_pool_keys[(pos_i, ci)] = (val_rows[pos_i].jd_ce, val_rows[ci].res_ce)
        vp_keys = list(val_pool_keys.keys())
        vp_logits = _predict_ce_logits(
            model, tokenizer, [val_pool_keys[k] for k in vp_keys], device, max_length, batch_size
        )
        vp_lookup = {k: float(v) for k, v in zip(vp_keys, vp_logits, strict=False)}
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

    return {
        "test": test_metrics,
        "val": val_metrics,
        "val_scores": val_logits,
        "test_scores": test_logits,
        "netsol_scores": netsol_logits,
    }


def _quick_val_composite_ce(model, tokenizer, val_rows: list[PairRow], val_pools: RankingPools, device: str, max_length: int, batch_size: int) -> dict[str, float]:
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    val_logits = _predict_ce_logits(model, tokenizer, [(r.jd_ce, r.res_ce) for r in val_rows], device, max_length, batch_size)
    y_val = np.asarray([r.label for r in val_rows], dtype=np.float64)
    bmask = np.isin(y_val, [0.0, 1.0])
    roc = float(roc_auc_score(y_val[bmask], val_logits[bmask])) if len(np.unique(y_val[bmask])) >= 2 else 0.5
    rho = _safe_corr(spearmanr, val_logits, y_val)

    pk: dict[tuple[int, int], tuple[str, str]] = {}
    for pos_i, cands in val_pools.hard_1v15:
        for ci in cands:
            pk[(pos_i, ci)] = (val_rows[pos_i].jd_ce, val_rows[ci].res_ce)
    keys = list(pk.keys())
    plogits = _predict_ce_logits(model, tokenizer, [pk[k] for k in keys], device, max_length, batch_size)
    plook = {k: float(v) for k, v in zip(keys, plogits, strict=False)}
    r_hard = _score_pool_metrics(val_pools.hard_1v15, lambda p, c: plook[(p, c)])
    comp = 0.45 * roc + 0.35 * rho + 0.20 * r_hard["ndcg5"]
    return {
        "val_roc_auc": round(roc, 4),
        "val_ordinal_spearman": round(rho, 4),
        "val_hard_ndcg5": round(r_hard["ndcg5"], 4),
        "val_composite": round(comp, 4),
    }


def _quick_val_composite_bi(model, val_rows: list[PairRow], val_pools: RankingPools, batch_size: int = 64) -> dict[str, float]:
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    vq = _encode_unique_bi(model, [f"{BGE_QUERY_PREFIX}{r.jd_bi}" for r in val_rows], batch_size=batch_size)
    vd = _encode_unique_bi(model, [r.res_bi for r in val_rows], batch_size=batch_size)
    sims = np.sum(vq * vd, axis=1)
    y_val = np.asarray([r.label for r in val_rows], dtype=np.float64)
    bmask = np.isin(y_val, [0.0, 1.0])
    roc = float(roc_auc_score(y_val[bmask], sims[bmask])) if len(np.unique(y_val[bmask])) >= 2 else 0.5
    rho = _safe_corr(spearmanr, sims, y_val)
    r_hard = _score_pool_metrics(val_pools.hard_1v15, lambda p, c: float(np.dot(vq[p], vd[c])))
    comp = 0.45 * roc + 0.35 * rho + 0.20 * r_hard["ndcg5"]
    return {
        "val_roc_auc": round(roc, 4),
        "val_ordinal_spearman": round(rho, 4),
        "val_hard_ndcg5": round(r_hard["ndcg5"], 4),
        "val_composite": round(comp, 4),
    }


def mine_hard_negatives(
    train_fit: list[PairRow],
    netsol_train: list[PairRow],
    dense_model_name: str,
    device: str,
    seed: int = 42,
    bm25_top_k: int = 25,
    dense_top_k: int = 25,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Mine same-JD, BM25+, and dense ANCE hard negatives strictly within train."""
    import numpy as np
    from rank_bm25 import BM25Plus
    from sentence_transformers import SentenceTransformer

    _log_step("Mining hard negatives (same-JD + BM25+ lexical + dense ANCE)...")
    rng = random.Random(seed)

    # Unique resume pool from train_fit + netsol_train
    res_map: dict[str, PairRow] = {}
    pos_by_jd: dict[str, list[PairRow]] = {}
    same_jd_no: dict[str, list[PairRow]] = {}
    same_jd_pot: dict[str, list[PairRow]] = {}
    forbidden_by_jd: dict[str, set[str]] = {}

    for r in train_fit:
        res_map.setdefault(r.res_hash, r)
        if r.label >= 0.75:
            pos_by_jd.setdefault(r.jd_hash, []).append(r)
            forbidden_by_jd.setdefault(r.jd_hash, set()).add(r.res_hash)
        elif r.label >= 0.25:
            same_jd_pot.setdefault(r.jd_hash, []).append(r)
            forbidden_by_jd.setdefault(r.jd_hash, set()).add(r.res_hash)
        else:
            same_jd_no.setdefault(r.jd_hash, []).append(r)

    for r in netsol_train:
        res_map.setdefault(r.res_hash, r)
        if r.label >= 0.74:
            pos_by_jd.setdefault(r.jd_hash, []).append(r)
            forbidden_by_jd.setdefault(r.jd_hash, set()).add(r.res_hash)
        elif r.label <= 0.50:
            same_jd_no.setdefault(r.jd_hash, []).append(r)

    unique_res_rows = list(res_map.values())
    res_hashes = [r.res_hash for r in unique_res_rows]
    bm25_corpus = [_tokenize_bm25(r.res_bi) or ["empty"] for r in unique_res_rows]
    bm25 = BM25Plus(bm25_corpus)

    unique_jds = [(jd_h, pos_list[0].jd_bi, pos_list[0].jd_ce, pos_list[0].jd_raw) for jd_h, pos_list in pos_by_jd.items()]

    # Dense mining with ash-myth/resumeiq-bge-small-v1 (fallback to BAAI/bge-small-en-v1.5)
    dense_vecs_res = None
    dense_vecs_jd = None
    try:
        try:
            miner = SentenceTransformer(dense_model_name, device=device)
        except Exception as exc:
            _log_step(f"Dense miner {dense_model_name} unavailable ({exc}); using BAAI/bge-small-en-v1.5")
            miner = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
        miner.max_seq_length = 384
        dense_vecs_jd = miner.encode(
            [f"{BGE_QUERY_PREFIX}{x[1]}" for x in unique_jds],
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        dense_vecs_res = miner.encode(
            [r.res_bi for r in unique_res_rows],
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        del miner
        _clear_cuda()
    except Exception as exc:
        _log_step(f"Dense ANCE mining skipped ({exc}); using same-JD + BM25+ only.")

    triplets: list[dict[str, str]] = []
    seen_triplets: set[tuple[str, str, str]] = set()
    counts = {"same_jd_no": 0, "same_jd_pot": 0, "bm25_hard": 0, "dense_hard": 0}

    def _add_triplet(pos_r: PairRow, neg_r: PairRow, source: str) -> None:
        key = (pos_r.jd_hash, pos_r.res_hash, neg_r.res_hash)
        if key in seen_triplets or pos_r.res_hash == neg_r.res_hash:
            return
        seen_triplets.add(key)
        triplets.append(
            {
                "jd_hash": pos_r.jd_hash,
                "jd_bi": pos_r.jd_bi,
                "jd_ce": pos_r.jd_ce,
                "jd_raw": pos_r.jd_raw,
                "pos_bi": pos_r.res_bi,
                "pos_ce": pos_r.res_ce,
                "pos_raw": pos_r.res_raw,
                "neg_bi": neg_r.res_bi,
                "neg_ce": neg_r.res_ce,
                "source": source,
            }
        )
        counts[source] += 1

    for j_idx, (jd_h, jd_bi, _jd_ce, _jd_raw) in enumerate(unique_jds):
        pos_list = pos_by_jd[jd_h]
        forbidden = forbidden_by_jd.get(jd_h, set())
        no_list = same_jd_no.get(jd_h, [])
        pot_list = same_jd_pot.get(jd_h, [])

        # Top-k BM25+ lexical distractors
        bm_scores = np.asarray(bm25.get_scores(_tokenize_bm25(jd_bi) or ["empty"]), dtype=np.float32)
        bm_order = np.argsort(-bm_scores)
        bm_cands = [
            unique_res_rows[int(idx)]
            for idx in bm_order[: max(bm25_top_k * 2, 40)]
            if res_hashes[int(idx)] not in forbidden
        ][:bm25_top_k]

        # Top-k Dense ANCE distractors
        dn_cands: list[PairRow] = []
        if dense_vecs_jd is not None and dense_vecs_res is not None:
            sims = dense_vecs_res @ dense_vecs_jd[j_idx]
            dn_order = np.argsort(-sims)
            dn_cands = [
                unique_res_rows[int(idx)]
                for idx in dn_order[: max(dense_top_k * 2, 40)]
                if res_hashes[int(idx)] not in forbidden
            ][:dense_top_k]

        for pos_r in pos_list:
            if no_list:
                _add_triplet(pos_r, rng.choice(no_list), "same_jd_no")
            if pot_list:
                _add_triplet(pos_r, rng.choice(pot_list), "same_jd_pot")
            if bm_cands:
                _add_triplet(pos_r, rng.choice(bm_cands[:10]), "bm25_hard")
            if dn_cands:
                _add_triplet(pos_r, rng.choice(dn_cands[:10]), "dense_hard")

    rng.shuffle(triplets)
    _log_step(f"Mined {len(triplets)} unique hard triplets | breakdown={counts}")
    return triplets, counts


def _clear_cuda() -> None:
    try:
        import gc

        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _train_ce_model(
    base_model_name: str,
    save_dir: Path,
    train_items: list[dict[str, Any]],
    val_rows: list[PairRow],
    val_pools: RankingPools,
    device: str,
    epochs: int,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_length: int,
    seed: int,
    mode: str = "teacher",  # "teacher" or "student"
    ranknet_weight: float = 0.20,
    distill_alpha: float = 0.50,
    label_tag: str = "CE",
) -> dict[str, Any]:
    """Train Cross-Encoder with FP16 AMP, cosine warmup, and best-epoch val_composite saving."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    _set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name, num_labels=1, ignore_mismatched_sizes=True
    ).to(device)

    class _PairDS(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.items[idx]

    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        enc = tokenizer(
            [b["jd"] for b in batch],
            [b["res"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([float(b["target"]) for b in batch], dtype=torch.float32)
        enc["weights"] = torch.tensor([float(b.get("weight", 1.0)) for b in batch], dtype=torch.float32)
        if mode == "student":
            enc["teacher_logits"] = torch.tensor([float(b["teacher_logit"]) for b in batch], dtype=torch.float32)
        return enc

    loader = DataLoader(_PairDS(train_items), batch_size=batch_size, shuffle=True, collate_fn=_collate, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) * epochs + grad_accum - 1) // grad_accum)
    warmup_steps = max(1, int(total_steps * 0.10))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1e9
    best_info: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    if save_dir.exists():
        shutil.rmtree(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    _log_step(
        f"[{label_tag}] Training {base_model_name} | items={len(train_items)} | "
        f"epochs={epochs} | bs={batch_size}x{grad_accum} | lr={lr} | mode={mode}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            labels = batch["labels"].to(device)
            weights = batch["weights"].to(device)
            t_logits = batch["teacher_logits"].to(device) if mode == "student" else None

            fwd_kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                fwd_kwargs["token_type_ids"] = token_type_ids

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**fwd_kwargs).logits.squeeze(-1)
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)

            logits_f32 = logits.float()
            bce_raw = F.binary_cross_entropy_with_logits(logits_f32, labels, reduction="none")
            bce_loss = (bce_raw * weights).sum() / weights.sum().clamp_min(1e-6)

            if mode == "teacher":
                # Batch-wise weighted RankNet pairwise loss directly boosts ROC-AUC & ordinal Spearman
                pair_loss = logits_f32.new_tensor(0.0)
                if ranknet_weight > 0.0 and logits_f32.numel() >= 2:
                    diff_y = labels.unsqueeze(1) - labels.unsqueeze(0)
                    mask = diff_y > 0.15
                    if mask.any():
                        diff_l = logits_f32.unsqueeze(1) - logits_f32.unsqueeze(0)
                        rn = F.softplus(-diff_l[mask]) * diff_y[mask]
                        pair_loss = rn.mean()
                loss = bce_loss + ranknet_weight * pair_loss
            else:
                # Student distillation: blend calibrated BCE + clipped teacher logit MSE
                mse_loss = F.mse_loss(logits_f32, t_logits.clamp(-8.0, 8.0))
                loss = (1.0 - distill_alpha) * bce_loss + distill_alpha * mse_loss

            loss_scaled = loss / grad_accum

            scaler.scale(loss_scaled).backward()
            running_loss += float(loss.detach().cpu().item())
            n_batches += 1

            if step % grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val_stat = _quick_val_composite_ce(model, tokenizer, val_rows, val_pools, device, max_length, max(batch_size, 32))
        avg_loss = running_loss / max(1, n_batches)
        ep_info = {"epoch": epoch, "train_loss": round(avg_loss, 4), **val_stat}
        history.append(ep_info)
        _log_step(f"[{label_tag}] epoch {epoch}/{epochs} | {ep_info}")

        if val_stat["val_composite"] >= best_score:
            best_score = val_stat["val_composite"]
            best_info = ep_info
            model.save_pretrained(str(save_dir))
            tokenizer.save_pretrained(str(save_dir))

    del model, optimizer, scheduler, scaler
    _clear_cuda()
    _log_step(f"[{label_tag}] Best checkpoint saved to {save_dir} | {best_info}")
    return {"best_epoch": best_info, "history": history}


def _bi_pass1_worker(args: argparse.Namespace) -> None:
    """DDP-safe worker for Bi-Encoder Pass 1 (MNRL + hard negatives + clause triplets)."""
    import torch
    import torch.distributed as dist
    from datasets import load_from_disk
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )

    try:
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:
        from sentence_transformers.losses import MultipleNegativesRankingLoss
        from sentence_transformers.training_args import BatchSamplers

    try:
        train_ds = load_from_disk(str(args.pass1_ds))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(args.bi_base)
        model.max_seq_length = 384
        train_loss = MultipleNegativesRankingLoss(model)

        # Compatibility across sentence-transformers v3 / v4 / v5
        ta_kwargs: dict[str, Any] = {
            "output_dir": str(Path("/tmp/resumeiq_v4_bi_pass1_ckpt")),
            "num_train_epochs": args.epochs_bi_pass1,
            "per_device_train_batch_size": args.bi_batch_size,
            "gradient_accumulation_steps": 2,
            "learning_rate": args.bi_lr_pass1,
            "warmup_steps": 0.1,
            "fp16": (device == "cuda"),
            "batch_sampler": BatchSamplers.NO_DUPLICATES,
            "save_strategy": "no",
            "logging_steps": 25,
            "report_to": "none",
            "dataloader_num_workers": 2 if device == "cuda" else 0,
            "dataloader_drop_last": len(train_ds) >= args.bi_batch_size * 2,
            "ddp_find_unused_parameters": True,
        }
        try:
            training_args = SentenceTransformerTrainingArguments(**ta_kwargs)
        except TypeError:
            ta_kwargs.pop("warmup_steps", None)
            ta_kwargs["warmup_ratio"] = 0.1
            training_args = SentenceTransformerTrainingArguments(**ta_kwargs)

        trainer = SentenceTransformerTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            loss=train_loss,
        )
        trainer.train()

        if int(os.environ.get("RANK", "0")) == 0:
            out_dir = Path(args.pass1_out)
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(out_dir))
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _train_bi_pass1(
    base_model_name: str,
    triplets: list[dict[str, str]],
    train_fit: list[PairRow],
    netsol_train: list[PairRow],
    pass1_out: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    gpu_count: int,
    seed: int,
) -> int:
    """Build Pass-1 MNRL dataset (doc hard triplets + clause triplets) and launch DDP with fallback."""
    from datasets import Dataset

    rng = random.Random(seed)
    anchors: list[str] = []
    positives: list[str] = []
    negatives: list[str] = []

    all_res_pool = [r.res_bi for r in train_fit] + [r.res_bi for r in netsol_train]
    for t in triplets:
        # Exclude Potential Fit from strict hard negatives in MNRL Pass 1 (handled ordinally in Pass 2!)
        if t["source"] == "same_jd_pot":
            continue
        anchors.append(f"{BGE_QUERY_PREFIX}{t['jd_bi']}")
        positives.append(t["pos_bi"])
        negatives.append(t["neg_bi"])

    # Clause-to-evidence triplets matching ResumeIQ online Bullet MaxSim
    good_pairs = [r for r in train_fit if r.label >= 0.75] + [r for r in netsol_train if r.label >= 0.74]
    for r in good_pairs:
        jd_clauses = _extract_clauses(r.jd_raw)
        res_clauses = _extract_clauses(r.res_raw)
        if jd_clauses and res_clauses and all_res_pool:
            jd_sub = rng.choice(jd_clauses[:10])
            res_sub = " ".join(rng.sample(res_clauses, min(2, len(res_clauses))))
            neg_sub = rng.choice(all_res_pool)[:360]
            anchors.append(f"{BGE_QUERY_PREFIX}{jd_sub}")
            positives.append(res_sub)
            negatives.append(neg_sub)

    idxs = list(range(len(anchors)))
    rng.shuffle(idxs)
    ds = Dataset.from_dict(
        {
            "anchor": [anchors[i] for i in idxs],
            "positive": [positives[i] for i in idxs],
            "negative": [negatives[i] for i in idxs],
        }
    )

    ds_cache = Path("/tmp/resumeiq_v4_bi_pass1_ds")
    if ds_cache.exists():
        shutil.rmtree(ds_cache)
    ds_cache.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(ds_cache))
    _log_step(f"[Bi-Pass1] Saved {len(ds)} MNRL triplets (hard doc + clause-to-evidence)")

    worker_cmd = [
        "--bi-pass1-worker",
        "--bi-base",
        base_model_name,
        "--pass1-ds",
        str(ds_cache),
        "--pass1-out",
        str(pass1_out),
        "--epochs-bi-pass1",
        str(epochs),
        "--bi-batch-size",
        str(batch_size),
        "--bi-lr-pass1",
        str(lr),
    ]

    trained_ok = False
    if gpu_count > 1:
        _log_step(f"[Bi-Pass1] Launching torchrun DDP across {gpu_count} GPUs...")
        ret = subprocess.run(["torchrun", f"--nproc_per_node={gpu_count}", __file__, *worker_cmd])
        trained_ok = ret.returncode == 0
        if not trained_ok:
            _log_step("[Bi-Pass1] torchrun exited non-zero; falling back cleanly to single GPU.")

    if not trained_ok:
        env = dict(os.environ)
        if gpu_count >= 1:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        subprocess.check_call([sys.executable, __file__, *worker_cmd], env=env)

    ckpt_tmp = Path("/tmp/resumeiq_v4_bi_pass1_ckpt")
    if ckpt_tmp.exists():
        shutil.rmtree(ckpt_tmp)
    if ds_cache.exists():
        shutil.rmtree(ds_cache)
    return len(ds)


def _train_bi_pass2_distill(
    pass1_dir: Path,
    final_dir: Path,
    cosent_items: list[tuple[str, str, float]],
    margin_items: list[tuple[str, str, str, float]],
    val_rows: list[PairRow],
    val_pools: RankingPools,
    device: str,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Pass 2 Bi-Encoder distillation: CoSENTLoss (ordinal/continuous) + scale-matched MarginMSELoss."""
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from transformers import get_cosine_schedule_with_warmup

    _set_seed(seed)
    model = SentenceTransformer(str(pass1_dir), device=device)
    model.max_seq_length = 384

    pass1_val = _quick_val_composite_bi(model, val_rows, val_pools, batch_size=max(batch_size, 32))
    best_score = pass1_val["val_composite"]
    best_info: dict[str, Any] = {"epoch": 0, "stage": "pass1", **pass1_val}
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    _log_step(f"[Bi-Pass2] Pass-1 baseline val={best_info}")

    def _encode_trainable(enc_model, texts: list[str]):
        features = enc_model.tokenize(texts)
        features = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in features.items()}
        out = enc_model(features)["sentence_embedding"]
        return F.normalize(out, p=2, dim=-1)

    def _cosent_loss(q_emb, d_emb, labels: torch.Tensor, scale: float = 20.0) -> torch.Tensor:
        sims = (q_emb * d_emb).sum(dim=-1) * scale
        diff_y = labels.unsqueeze(1) - labels.unsqueeze(0)
        mask = diff_y > 0.04
        if not mask.any():
            return sims.sum() * 0.0
        diff_s = sims.unsqueeze(0) - sims.unsqueeze(1)  # s_j - s_i where y_i > y_j
        masked_diffs = diff_s[mask]
        zero = masked_diffs.new_zeros(1)
        return torch.logsumexp(torch.cat([zero, masked_diffs], dim=0), dim=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_c_steps = max(1, (len(cosent_items) + batch_size - 1) // batch_size)
    n_m_steps = max(0, (len(margin_items) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * (n_c_steps + n_m_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total_steps * 0.1)), total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(seed)
    history: list[dict[str, Any]] = [best_info]

    for epoch in range(1, epochs + 1):
        model.train()
        c_shuf = list(cosent_items)
        m_shuf = list(margin_items)
        rng.shuffle(c_shuf)
        rng.shuffle(m_shuf)

        c_batches = [c_shuf[i : i + batch_size] for i in range(0, len(c_shuf), batch_size)]
        m_batches = [m_shuf[i : i + batch_size] for i in range(0, len(m_shuf), batch_size)]
        schedule = [("cosent", b) for b in c_batches] + [("margin", b) for b in m_batches]
        rng.shuffle(schedule)

        c_losses: list[float] = []
        m_losses: list[float] = []
        for kind, batch in schedule:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if kind == "cosent":
                    q_emb = _encode_trainable(model, [x[0] for x in batch])
                    d_emb = _encode_trainable(model, [x[1] for x in batch])
                else:
                    q_emb = _encode_trainable(model, [x[0] for x in batch])
                    p_emb = _encode_trainable(model, [x[1] for x in batch])
                    n_emb = _encode_trainable(model, [x[2] for x in batch])

            # Compute CoSENT logsumexp and MarginMSE in FP32 to avoid FP16 exp() overflow!
            if kind == "cosent":
                lbls = torch.tensor([x[2] for x in batch], dtype=torch.float32, device=device)
                loss = _cosent_loss(q_emb.float(), d_emb.float(), lbls, scale=20.0)
                c_losses.append(float(loss.detach().cpu().item()))
            else:
                t_margin = torch.tensor([x[3] for x in batch], dtype=torch.float32, device=device).clamp(-10.0, 10.0)
                # Scale cosine margin (~0..0.5) by 10.0 to match Cross-Encoder teacher logit margin scale!
                s_margin = ((q_emb.float() * p_emb.float()).sum(dim=-1) - (q_emb.float() * n_emb.float()).sum(dim=-1)) * 10.0
                loss = F.mse_loss(s_margin, t_margin)
                m_losses.append(float(loss.detach().cpu().item()))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        model.eval()
        val_stat = _quick_val_composite_bi(model, val_rows, val_pools, batch_size=max(batch_size, 32))
        ep_info = {
            "epoch": epoch,
            "stage": "pass2_distill",
            "cosent_loss": round(sum(c_losses) / max(1, len(c_losses)), 4),
            "margin_mse_loss": round(sum(m_losses) / max(1, len(m_losses)), 4),
            **val_stat,
        }
        history.append(ep_info)
        _log_step(f"[Bi-Pass2] epoch {epoch}/{epochs} | {ep_info}")

        if val_stat["val_composite"] >= best_score:
            best_score = val_stat["val_composite"]
            best_info = ep_info
            model.save_pretrained(str(final_dir))

    del model, optimizer, scheduler, scaler
    _clear_cuda()
    _log_step(f"[Bi-Pass2] Best bi-encoder v2 saved to {final_dir} | {best_info}")
    return {"best_epoch": best_info, "history": history}


def _compute_bm25_and_overlap(rows: list[PairRow]):
    """Compute leak-free lexical BM25 score and token-overlap Jaccard ratio per pair."""
    import numpy as np
    from rank_bm25 import BM25Plus

    corpus = [_tokenize_bm25(r.res_bi) or ["empty"] for r in rows]
    bm25 = BM25Plus(corpus)
    raw_bm25 = np.zeros(len(rows), dtype=np.float64)
    overlap = np.zeros(len(rows), dtype=np.float64)

    # Cache per unique JD so scoring is fast
    cache: dict[str, np.ndarray] = {}
    for i, r in enumerate(rows):
        q_tok = _tokenize_bm25(r.jd_bi)
        if r.jd_hash not in cache:
            cache[r.jd_hash] = np.asarray(bm25.get_scores(q_tok or ["empty"]), dtype=np.float64)
        raw_bm25[i] = cache[r.jd_hash][i]
        qs = set(q_tok)
        rs = set(_tokenize_bm25(r.res_bi))
        overlap[i] = len(qs & rs) / max(1, len(qs))

    # Normalize BM25 smoothly to [0, 1] via robust percentile scaling
    lo, hi = float(np.percentile(raw_bm25, 2)), float(np.percentile(raw_bm25, 98))
    bm25_norm = np.clip((raw_bm25 - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return bm25_norm, overlap


def _compute_rrf_feature(rows: list[PairRow], feat_list: list[Any], k: int = 60):
    import numpy as np

    rrf = np.zeros(len(rows), dtype=np.float64)
    by_jd: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_jd.setdefault(r.jd_hash, []).append(i)

    for idxs in by_jd.values():
        arr = np.array(idxs, dtype=np.int32)
        if len(arr) < 2:
            # Global fallback average when only 1 resume exists for a JD
            rrf[arr] = np.mean([f[arr] for f in feat_list], axis=0)
            continue
        acc = np.zeros(len(arr), dtype=np.float64)
        for f in feat_list:
            vals = f[arr]
            order = np.argsort(-vals)
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(arr) + 1)
            acc += 1.0 / (k + ranks)
        lo, hi = float(acc.min()), float(acc.max())
        rrf[arr] = (acc - lo) / max(hi - lo, 1e-6)
    return rrf


def _eval_simple_scores(
    rows: list[PairRow],
    scores,
    netsol_scores=None,
    netsol_rows=None,
    temperature=None,
    bias=None,
) -> dict[str, float]:
    import numpy as np
    from scipy.stats import kendalltau, spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score

    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray([r.label for r in rows], dtype=np.float64)
    bmask = np.isin(y, [0.0, 1.0])
    roc = float(roc_auc_score(y[bmask], s[bmask])) if len(np.unique(y[bmask])) >= 2 else 0.5
    pr = float(average_precision_score(y[bmask], s[bmask])) if len(np.unique(y[bmask])) >= 2 else 0.5
    rho = _safe_corr(spearmanr, s, y)
    tau = _safe_corr(kendalltau, s, y)
    if temperature is None or bias is None:
        t_fit, b_fit = _fit_platt(s[bmask], y[bmask].astype(np.int32))
    else:
        t_fit, b_fit = temperature, bias
    ece = _compute_ece(_apply_platt(s[bmask], t_fit, b_fit), y[bmask].astype(np.int32))
    out = {
        "fit_roc_auc": round(roc, 4),
        "fit_pr_auc": round(pr, 4),
        "ordinal_spearman_rho": round(rho, 4),
        "ordinal_kendall_tau": round(tau, 4),
        "ece": round(ece, 4),
    }
    if netsol_scores is not None and netsol_rows is not None and len(netsol_rows) >= 3:
        ny = np.asarray([r.label for r in netsol_rows], dtype=np.float64)
        out["netsol_spearman_rho"] = round(_safe_corr(spearmanr, netsol_scores, ny), 4)
    return out


def run_meta_ranker_stage(
    val_rows: list[PairRow],
    test_3class: list[PairRow],
    netsol_val: list[PairRow],
    val_feats: dict[str, Any],
    test_feats: dict[str, Any],
    netsol_feats: dict[str, Any],
    calibration_map: dict[str, dict[str, float]],
    out_path: Path,
) -> dict[str, Any]:
    """Fit & compare meta-rankers strictly OOF by JD-group on held-out val_rows and export ResumeIQ weights."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import GroupKFold

    _log_step("Running Stage-4 Meta-Ranker calibration & OOF comparison...")

    def _build_matrix(feats: dict[str, Any], rows: list[PairRow]):
        ce_prob = _apply_platt(
            feats["ce_v1"],
            calibration_map["resumeiq-reranker-v1"]["temperature"],
            calibration_map["resumeiq-reranker-v1"]["bias"],
        )
        bi_prob = _apply_platt(
            feats["bi_v2"],
            calibration_map["resumeiq-bge-small-v2"]["temperature"],
            calibration_map["resumeiq-bge-small-v2"]["bias"],
        )
        bm25, overlap = _compute_bm25_and_overlap(rows)
        rrf = _compute_rrf_feature(rows, [bm25, bi_prob, ce_prob])
        X = np.column_stack([ce_prob, bi_prob, bm25, rrf, overlap])
        return X, ce_prob, bi_prob, bm25, rrf, overlap

    X_val, v_ce, v_bi, v_bm25, v_rrf, v_ov = _build_matrix(val_feats, val_rows)
    X_test, t_ce, t_bi, t_bm25, t_rrf, t_ov = _build_matrix(test_feats, test_3class)
    X_net, n_ce, n_bi, n_bm25, n_rrf, n_ov = _build_matrix(netsol_feats, netsol_val)

    y_val = np.asarray([r.label for r in val_rows], dtype=np.float64)
    groups = np.asarray([r.jd_hash for r in val_rows])
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, max(2, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    # 1. Raw models
    comp_val: dict[str, Any] = {
        "raw_bi_v2": _eval_simple_scores(val_rows, val_feats["bi_v2"]),
        "raw_ce_v1": _eval_simple_scores(val_rows, val_feats["ce_v1"]),
        "raw_minilm_v1": _eval_simple_scores(val_rows, val_feats["minilm_v1"]),
    }
    comp_test: dict[str, Any] = {
        "raw_bi_v2": _eval_simple_scores(
            test_3class,
            test_feats["bi_v2"],
            netsol_feats["bi_v2"],
            netsol_val,
            **calibration_map["resumeiq-bge-small-v2"],
        ),
        "raw_ce_v1": _eval_simple_scores(
            test_3class,
            test_feats["ce_v1"],
            netsol_feats["ce_v1"],
            netsol_val,
            **calibration_map["resumeiq-reranker-v1"],
        ),
        "raw_minilm_v1": _eval_simple_scores(
            test_3class,
            test_feats["minilm_v1"],
            netsol_feats["minilm_v1"],
            netsol_val,
            **calibration_map["resumeiq-minilm-reranker-v1"],
        ),
    }

    # 2. Simplex grid search for optimal non-negative Weighted Blend (CE-v1 + Bi-v2 + BM25)
    best_w = (0.65, 0.25, 0.10)
    best_obj = -1e9
    for w_ce in np.linspace(0.30, 0.85, 12):
        for w_bi in np.linspace(0.05, 0.55, 11):
            w_bm = 1.0 - w_ce - w_bi
            if w_bm < 0.0 or w_bm > 0.35:
                continue
            blend = w_ce * v_ce + w_bi * v_bi + w_bm * v_bm25
            m = _eval_simple_scores(val_rows, blend)
            obj = 0.55 * m["fit_roc_auc"] + 0.45 * m["ordinal_spearman_rho"]
            if obj > best_obj:
                best_obj = obj
                best_w = (float(w_ce), float(w_bi), float(w_bm))

    w_ce, w_bi, w_bm = best_w
    blend_val = w_ce * v_ce + w_bi * v_bi + w_bm * v_bm25
    blend_test = w_ce * t_ce + w_bi * t_bi + w_bm * t_bm25
    blend_net = w_ce * n_ce + w_bi * n_bi + w_bm * n_bm25
    comp_val["weighted_blend_ce_bi_bm25"] = _eval_simple_scores(val_rows, blend_val)
    comp_test["weighted_blend_ce_bi_bm25"] = _eval_simple_scores(test_3class, blend_test, blend_net, netsol_val)

    # 3. OOF Calibrated Logistic + Ridge Stackers over [ce_prob, bi_prob, bm25, rrf, overlap]
    oof_ridge = np.zeros(len(val_rows), dtype=np.float64)
    oof_logreg = np.zeros(len(val_rows), dtype=np.float64)
    for tr_idx, va_idx in gkf.split(X_val, y_val, groups):
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_val[tr_idx], y_val[tr_idx])
        oof_ridge[va_idx] = ridge.predict(X_val[va_idx])

        b_tr = np.isin(y_val[tr_idx], [0.0, 1.0])
        if len(np.unique(y_val[tr_idx][b_tr])) >= 2:
            clf = LogisticRegression(C=1.0, solver="lbfgs")
            clf.fit(X_val[tr_idx][b_tr], y_val[tr_idx][b_tr].astype(np.int32))
            oof_logreg[va_idx] = clf.predict_proba(X_val[va_idx])[:, 1]
        else:
            oof_logreg[va_idx] = blend_val[va_idx]

    comp_val["oof_ridge_stacker"] = _eval_simple_scores(val_rows, oof_ridge)
    comp_val["oof_logistic_stacker"] = _eval_simple_scores(val_rows, oof_logreg)

    full_ridge = Ridge(alpha=1.0).fit(X_val, y_val)
    comp_test["oof_ridge_stacker"] = _eval_simple_scores(
        test_3class, full_ridge.predict(X_test), full_ridge.predict(X_net), netsol_val
    )
    b_all = np.isin(y_val, [0.0, 1.0])
    if len(np.unique(y_val[b_all])) >= 2:
        full_lr = LogisticRegression(C=1.0, solver="lbfgs").fit(X_val[b_all], y_val[b_all].astype(np.int32))
        comp_test["oof_logistic_stacker"] = _eval_simple_scores(
            test_3class,
            full_lr.predict_proba(X_test)[:, 1],
            full_lr.predict_proba(X_net)[:, 1],
            netsol_val,
        )

    # 4. Optional LightGBM LGBMRanker / Regressor OOF comparison
    try:
        import lightgbm as lgb

        oof_lgb = np.zeros(len(val_rows), dtype=np.float64)
        for tr_idx, va_idx in gkf.split(X_val, y_val, groups):
            # Sort training indices by group for LGBMRanker
            tr_order = np.argsort(groups[tr_idx])
            tr_sorted = tr_idx[tr_order]
            _, tr_counts = np.unique(groups[tr_sorted], return_counts=True)
            y_int = np.round(y_val[tr_sorted] * 2.0).astype(np.int32)
            ranker = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=7,
                min_child_samples=10,
                subsample=0.8,
                colsample_bytree=0.8,
                verbose=-1,
                random_state=42,
            )
            ranker.fit(X_val[tr_sorted], y_int, group=tr_counts)
            oof_lgb[va_idx] = ranker.predict(X_val[va_idx])

        all_order = np.argsort(groups)
        _, all_counts = np.unique(groups[all_order], return_counts=True)
        full_ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=7,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1,
            random_state=42,
        )
        full_ranker.fit(X_val[all_order], np.round(y_val[all_order] * 2.0).astype(np.int32), group=all_counts)
        comp_val["oof_lightgbm_ranker"] = _eval_simple_scores(val_rows, oof_lgb)
        comp_test["oof_lightgbm_ranker"] = _eval_simple_scores(
            test_3class, full_ranker.predict(X_test), full_ranker.predict(X_net), netsol_val
        )
    except Exception as exc:
        comp_val["oof_lightgbm_ranker"] = {"status": f"skipped ({exc})"}

    # Map learned non-negative neural ratios onto ResumeIQ's exact online SENIORITY_WEIGHTS schema
    base_tiers: dict[str, dict[str, float]] = {
        "intern_entry": {
            "cross_encoder": 0.28,
            "bi_encoder": 0.18,
            "bm25": 0.05,
            "must_have": 0.24,
            "nice_to_have": 0.04,
            "quantified_impact": 0.08,
            "project_depth": 0.06,
            "experience": 0.04,
            "academic": 0.02,
            "education": 0.01,
        },
        "mid_level": {
            "cross_encoder": 0.28,
            "bi_encoder": 0.16,
            "bm25": 0.05,
            "must_have": 0.22,
            "nice_to_have": 0.04,
            "quantified_impact": 0.07,
            "project_depth": 0.04,
            "experience": 0.11,
            "academic": 0.01,
            "education": 0.02,
        },
        "senior_lead": {
            "cross_encoder": 0.28,
            "bi_encoder": 0.14,
            "bm25": 0.04,
            "must_have": 0.20,
            "nice_to_have": 0.04,
            "quantified_impact": 0.07,
            "project_depth": 0.03,
            "experience": 0.17,
            "academic": 0.01,
            "education": 0.02,
        },
    }

    weights_by_tier: dict[str, dict[str, float]] = {}
    for tier, base_w in base_tiers.items():
        neural_budget = base_w["cross_encoder"] + base_w["bi_encoder"] + base_w["bm25"]
        updated = dict(base_w)
        updated["cross_encoder"] = round(neural_budget * w_ce, 4)
        updated["bi_encoder"] = round(neural_budget * w_bi, 4)
        updated["bm25"] = round(neural_budget - updated["cross_encoder"] - updated["bi_encoder"], 4)
        # Ensure exact sum == 1.0
        drift = round(1.0 - sum(updated.values()), 4)
        updated["must_have"] = round(updated["must_have"] + drift, 4)
        weights_by_tier[tier] = updated

    payload = {
        "schema_version": "4.0",
        "feature_names_meta": ["cross_encoder_prob", "bi_encoder_prob", "bm25_norm", "rrf_score", "skill_overlap"],
        "neural_blend_weights": {
            "cross_encoder": round(w_ce, 4),
            "bi_encoder": round(w_bi, 4),
            "bm25": round(w_bm, 4),
        },
        "calibration": calibration_map,
        "ridge_coefficients": {
            "intercept": round(float(full_ridge.intercept_), 4),
            "coefs": [round(float(c), 4) for c in full_ridge.coef_.tolist()],
        },
        "weights_by_tier": weights_by_tier,
        "meta_ranker_eval": {
            "oof_folds": n_splits,
            "val_oof": comp_val,
            "test": comp_test,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _log_step(f"Saved meta-ranker weights & calibration to {out_path}")
    return payload


def _parse_args() -> argparse.Namespace:
    default_out = Path("/kaggle/working") if os.path.exists("/kaggle/working") else Path("./kaggle_v4_output")
    parser = argparse.ArgumentParser(description="ResumeIQ v4.0 Kaggle 2xT4 training & distillation pipeline.")
    parser.add_argument("--output-root", type=Path, default=default_out)
    parser.add_argument("--bi-base", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--bi-v1-ref", default="ash-myth/resumeiq-bge-small-v1")
    parser.add_argument("--ce-base", default="BAAI/bge-reranker-base")
    parser.add_argument("--minilm-base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--epochs-teacher", type=int, default=4)
    parser.add_argument("--epochs-bi-pass1", type=int, default=2)
    parser.add_argument("--epochs-bi-pass2", type=int, default=2)
    parser.add_argument("--epochs-student", type=int, default=4)
    parser.add_argument("--teacher-lr", type=float, default=2e-5)
    parser.add_argument("--teacher-batch-size", type=int, default=16)
    parser.add_argument("--teacher-grad-accum", type=int, default=2)
    parser.add_argument("--bi-batch-size", type=int, default=32)
    parser.add_argument("--bi-lr-pass1", type=float, default=2e-5)
    parser.add_argument("--bi-lr-pass2", type=float, default=1.5e-5)
    parser.add_argument("--student-lr", type=float, default=3e-5)
    parser.add_argument("--student-batch-size", type=int, default=32)
    parser.add_argument("--max-ce-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="Fast tiny end-to-end validation run.")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic dataset (with --smoke-test).")
    parser.add_argument("--skip-pip", action="store_true")
    parser.add_argument("--reuse-teacher", action="store_true", help="Reuse existing output_root/resumeiq-reranker-v1 checkpoint")
    parser.add_argument("--reuse-bi-pass1", type=Path, default=None, help="Reuse existing Bi-Encoder Pass-1 checkpoint dir")
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument("--max-netsol-rows", type=int, default=None)

    # Internal torchrun worker flags
    parser.add_argument("--bi-pass1-worker", action="store_true")
    parser.add_argument("--pass1-ds", default="")
    parser.add_argument("--pass1-out", default="")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.bi_pass1_worker:
        _bi_pass1_worker(args)
        return

    if args.smoke_test:
        args.epochs_teacher = 1
        args.epochs_bi_pass1 = 1
        args.epochs_bi_pass2 = 1
        args.epochs_student = 1
        args.max_train_rows = args.max_train_rows or 90
        args.max_test_rows = args.max_test_rows or 60
        args.max_netsol_rows = args.max_netsol_rows or 40
        args.teacher_batch_size = min(args.teacher_batch_size, 8)
        args.bi_batch_size = min(args.bi_batch_size, 8)
        args.student_batch_size = min(args.student_batch_size, 8)
        args.max_ce_len = min(args.max_ce_len, 256)

    _ensure_dependencies(skip_install=args.skip_pip)
    _set_seed(args.seed)

    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device = "cuda" if gpu_count > 0 else "cpu"
    args.output_root.mkdir(parents=True, exist_ok=True)
    _log_resources(f"Startup | device={device} | gpu_count={gpu_count} | out={args.output_root}")

    # ------------------------------------------------------------------
    # Stage 1: Leak-free datasets + ranking pools
    # ------------------------------------------------------------------
    splits = build_splits(
        seed=args.seed,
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

    # ------------------------------------------------------------------
    # Baseline Evaluations (standardized 4 suites)
    # ------------------------------------------------------------------
    all_models_metrics: dict[str, Any] = {}
    calibration_map: dict[str, dict[str, float]] = {}

    _log_step(f"Evaluating Bi-Encoder baseline: {args.bi_base}")
    m_bi_base = SentenceTransformer(args.bi_base, device=device)
    m_bi_base.max_seq_length = 384
    bi_base_eval = evaluate_bi_encoder(m_bi_base, val_fit, test_3class, netsol_val, test_pools, val_pools, seed=args.seed)
    all_models_metrics["bge_small_base"] = bi_base_eval["test"]
    del m_bi_base
    _clear_cuda()

    if args.bi_v1_ref and not args.synthetic:
        try:
            _log_step(f"Evaluating Bi-Encoder v1 reference: {args.bi_v1_ref}")
            m_bi_v1 = SentenceTransformer(args.bi_v1_ref, device=device)
            m_bi_v1.max_seq_length = 384
            bi_v1_eval = evaluate_bi_encoder(m_bi_v1, val_fit, test_3class, netsol_val, test_pools, val_pools, seed=args.seed)
            all_models_metrics["resumeiq_bge_small_v1"] = bi_v1_eval["test"]
            del m_bi_v1
            _clear_cuda()
        except Exception as exc:
            _log_step(f"Skipping v1 reference evaluation ({exc})")

    # ------------------------------------------------------------------
    # Stage 1b: Hard-Negative Mining (same-JD + BM25+ + Dense ANCE)
    # ------------------------------------------------------------------
    triplets, hn_counts = mine_hard_negatives(
        train_fit=train_fit,
        netsol_train=netsol_train,
        dense_model_name=args.bi_v1_ref if not args.synthetic else args.bi_base,
        device=device,
        seed=args.seed,
    )

    # ------------------------------------------------------------------
    # Stage 2: Cross-Encoder Teacher (bge-reranker-base -> v1)
    # ------------------------------------------------------------------
    teacher_dir = args.output_root / "resumeiq-reranker-v1"
    _log_step(f"Evaluating Cross-Encoder teacher baseline: {args.ce_base}")
    ce_tok_base = AutoTokenizer.from_pretrained(args.ce_base)
    ce_mod_base = AutoModelForSequenceClassification.from_pretrained(
        args.ce_base, num_labels=1, ignore_mismatched_sizes=True
    ).to(device)
    ce_base_eval = evaluate_cross_encoder(
        ce_mod_base, ce_tok_base, val_fit, test_3class, netsol_val, test_pools, val_pools, device=device, max_length=args.max_ce_len, seed=args.seed
    )
    all_models_metrics["bge_reranker_base"] = ce_base_eval["test"]
    del ce_mod_base, ce_tok_base
    _clear_cuda()

    n_pos = sum(1 for r in train_fit if r.label >= 0.75)
    n_neg = sum(1 for r in train_fit if r.label <= 0.25)
    w_pos = max(1.0, min(2.5, n_neg / max(n_pos, 1)))
    teacher_items: list[dict[str, Any]] = []
    for r in train_fit:
        w = w_pos if r.label >= 0.75 else 1.0
        teacher_items.append({"jd": r.jd_ce, "res": r.res_ce, "target": r.label, "weight": w})
    for r in netsol_train:
        teacher_items.append({"jd": r.jd_ce, "res": r.res_ce, "target": r.label, "weight": 1.2})
    # Add cross-JD mined hard negatives with modest weight so calibration remains sharp
    hard_extra_added = 0
    seen_hn_pair: set[tuple[str, str]] = set()
    for t in triplets:
        if t["source"] in ("bm25_hard", "dense_hard"):
            key = (t["jd_hash"], _text_hash(t["neg_ce"]))
            if key in seen_hn_pair:
                continue
            seen_hn_pair.add(key)
            teacher_items.append({"jd": t["jd_ce"], "res": t["neg_ce"], "target": 0.0, "weight": 0.6})
            hard_extra_added += 1

    if args.reuse_teacher and teacher_dir.exists() and (teacher_dir / "config.json").exists():
        _log_step(f"[Teacher-CE] Reusing existing checkpoint at {teacher_dir}")
        teacher_train_log = [{"reused": True}]
    else:
        teacher_train_log = _train_ce_model(
            base_model_name=args.ce_base,
            save_dir=teacher_dir,
            train_items=teacher_items,
            val_rows=val_fit,
            val_pools=val_pools,
            device=device,
            epochs=args.epochs_teacher,
            lr=args.teacher_lr,
            batch_size=args.teacher_batch_size,
            grad_accum=args.teacher_grad_accum,
            max_length=args.max_ce_len,
            seed=args.seed,
            mode="teacher",
            ranknet_weight=0.20,
            label_tag="Teacher-CE",
        )

    _log_step("Evaluating trained Cross-Encoder teacher (resumeiq-reranker-v1)...")
    t_tok = AutoTokenizer.from_pretrained(str(teacher_dir))
    t_mod = AutoModelForSequenceClassification.from_pretrained(str(teacher_dir)).to(device)
    teacher_eval = evaluate_cross_encoder(
        t_mod, t_tok, val_fit, test_3class, netsol_val, test_pools, val_pools, device=device, max_length=args.max_ce_len, seed=args.seed
    )
    all_models_metrics["resumeiq_reranker_v1"] = teacher_eval["test"]
    calibration_map["resumeiq-reranker-v1"] = {
        "temperature": teacher_eval["test"]["calibration_temperature"],
        "bias": teacher_eval["test"]["calibration_bias"],
    }
    _log_step(f"Teacher v1 metrics: {json.dumps(teacher_eval['test'])}")

    # ------------------------------------------------------------------
    # Soft-Logit Generation from best teacher (train pairs + triplets + val)
    # ------------------------------------------------------------------
    _log_step("Generating teacher soft logits for train pairs, hard triplets, and held-out val...")
    all_train_rows = train_fit + netsol_train
    train_t_logits = _predict_ce_logits(
        t_mod, t_tok, [(r.jd_ce, r.res_ce) for r in all_train_rows], device, args.max_ce_len, max(args.teacher_batch_size, 32)
    )
    # Score triplets (pos, neg) with dedup built inside _predict_ce_logits
    distill_triplets = [t for t in triplets if t["source"] in ("same_jd_no", "same_jd_pot", "bm25_hard", "dense_hard")]
    trip_pos_logits = _predict_ce_logits(
        t_mod, t_tok, [(t["jd_ce"], t["pos_ce"]) for t in distill_triplets], device, args.max_ce_len, max(args.teacher_batch_size, 32)
    )
    trip_neg_logits = _predict_ce_logits(
        t_mod, t_tok, [(t["jd_ce"], t["neg_ce"]) for t in distill_triplets], device, args.max_ce_len, max(args.teacher_batch_size, 32)
    )
    # Held-out teacher logits for extra cross-JD hard negs used in student CE
    hn_items_raw = [t for t in triplets if t["source"] in ("bm25_hard", "dense_hard")]
    hn_seen_stu: set[tuple[str, str]] = set()
    hn_stu_list: list[dict[str, str]] = []
    for t in hn_items_raw:
        k = (t["jd_hash"], _text_hash(t["neg_ce"]))
        if k not in hn_seen_stu:
            hn_seen_stu.add(k)
            hn_stu_list.append(t)
    hn_stu_logits = _predict_ce_logits(
        t_mod, t_tok, [(t["jd_ce"], t["neg_ce"]) for t in hn_stu_list], device, args.max_ce_len, max(args.teacher_batch_size, 32)
    )

    del t_mod, t_tok
    _clear_cuda()
    _log_resources("Post-Teacher")

    # ------------------------------------------------------------------
    # Stage 3a: Bi-Encoder v2 (Pass 1 MNRL + Pass 2 CoSENT/MarginMSE)
    # ------------------------------------------------------------------
    pass1_tmp = Path("/tmp/resumeiq_v4_bi_pass1") if os.path.exists("/kaggle/working") else (args.output_root / "_bi_pass1_tmp")
    bi_v2_dir = args.output_root / "resumeiq-bge-small-v2"
    if args.reuse_bi_pass1 is not None and args.reuse_bi_pass1.exists():
        _log_step(f"[Bi-Pass1] Reusing existing checkpoint at {args.reuse_bi_pass1}")
        pass1_src = args.reuse_bi_pass1
        n_pass1_triplets = len(triplets)
        cleanup_pass1 = False
    else:
        pass1_src = pass1_tmp
        cleanup_pass1 = True
        n_pass1_triplets = _train_bi_pass1(
            base_model_name=args.bi_base,
            triplets=triplets,
            train_fit=train_fit,
            netsol_train=netsol_train,
            pass1_out=pass1_tmp,
            epochs=args.epochs_bi_pass1,
            batch_size=args.bi_batch_size,
            lr=args.bi_lr_pass1,
            gpu_count=gpu_count,
            seed=args.seed,
        )

    cosent_items = [
        (f"{BGE_QUERY_PREFIX}{r.jd_bi}", r.res_bi, float(0.5 * r.label + 0.5 * _sigmoid(float(tl))))
        for r, tl in zip(all_train_rows, train_t_logits, strict=True)
    ]
    margin_items = []
    for t, pl, nl in zip(distill_triplets, trip_pos_logits, trip_neg_logits, strict=True):
        margin = float(pl - nl)
        if margin > 0.05:
            margin_items.append((f"{BGE_QUERY_PREFIX}{t['jd_bi']}", t["pos_bi"], t["neg_bi"], margin))

    _log_step(f"[Bi-Pass2] Prepared cosent_items={len(cosent_items)} | positive margin_items={len(margin_items)}")
    bi_pass2_log = _train_bi_pass2_distill(
        pass1_dir=pass1_src,
        final_dir=bi_v2_dir,
        cosent_items=cosent_items,
        margin_items=margin_items,
        val_rows=val_fit,
        val_pools=val_pools,
        device=device,
        epochs=args.epochs_bi_pass2,
        lr=args.bi_lr_pass2,
        batch_size=args.bi_batch_size,
        seed=args.seed,
    )
    if cleanup_pass1 and pass1_tmp.exists():
        shutil.rmtree(pass1_tmp)

    _log_step("Evaluating Bi-Encoder v2 (resumeiq-bge-small-v2)...")
    m_bi_v2 = SentenceTransformer(str(bi_v2_dir), device=device)
    m_bi_v2.max_seq_length = 384
    bi_v2_eval = evaluate_bi_encoder(m_bi_v2, val_fit, test_3class, netsol_val, test_pools, val_pools, seed=args.seed)
    bi_v2_netsol = bi_v2_eval["netsol_scores"]
    all_models_metrics["resumeiq_bge_small_v2"] = bi_v2_eval["test"]
    calibration_map["resumeiq-bge-small-v2"] = {
        "temperature": bi_v2_eval["test"]["calibration_temperature"],
        "bias": bi_v2_eval["test"]["calibration_bias"],
    }
    del m_bi_v2
    _clear_cuda()
    _log_step(f"Bi-Encoder v2 metrics: {json.dumps(bi_v2_eval['test'])}")

    # ------------------------------------------------------------------
    # Stage 3b: CPU Cross-Encoder Student (MiniLM-L-6-v2 -> v1)
    # ------------------------------------------------------------------
    minilm_dir = args.output_root / "resumeiq-minilm-reranker-v1"
    _log_step(f"Evaluating MiniLM baseline: {args.minilm_base}")
    ml_tok_base = AutoTokenizer.from_pretrained(args.minilm_base)
    ml_mod_base = AutoModelForSequenceClassification.from_pretrained(
        args.minilm_base, num_labels=1, ignore_mismatched_sizes=True
    ).to(device)
    ml_base_eval = evaluate_cross_encoder(
        ml_mod_base, ml_tok_base, val_fit, test_3class, netsol_val, test_pools, val_pools, device=device, max_length=args.max_ce_len, seed=args.seed
    )
    all_models_metrics["minilm_reranker_base"] = ml_base_eval["test"]
    del ml_mod_base, ml_tok_base
    _clear_cuda()

    student_items: list[dict[str, Any]] = []
    for r, tl in zip(all_train_rows, train_t_logits, strict=True):
        blended = float(0.5 * r.label + 0.5 * _sigmoid(float(tl)))
        student_items.append(
            {"jd": r.jd_ce, "res": r.res_ce, "target": blended, "teacher_logit": float(tl), "weight": 1.0}
        )
    for t, tl in zip(hn_stu_list, hn_stu_logits, strict=True):
        blended = float(0.5 * 0.0 + 0.5 * _sigmoid(float(tl)))
        student_items.append(
            {"jd": t["jd_ce"], "res": t["neg_ce"], "target": blended, "teacher_logit": float(tl), "weight": 0.6}
        )

    student_train_log = _train_ce_model(
        base_model_name=args.minilm_base,
        save_dir=minilm_dir,
        train_items=student_items,
        val_rows=val_fit,
        val_pools=val_pools,
        device=device,
        epochs=args.epochs_student,
        lr=args.student_lr,
        batch_size=args.student_batch_size,
        grad_accum=1,
        max_length=args.max_ce_len,
        seed=args.seed,
        mode="student",
        distill_alpha=0.50,
        label_tag="Student-MiniLM",
    )

    _log_step("Evaluating distilled MiniLM student (resumeiq-minilm-reranker-v1)...")
    s_tok = AutoTokenizer.from_pretrained(str(minilm_dir))
    s_mod = AutoModelForSequenceClassification.from_pretrained(str(minilm_dir)).to(device)
    student_eval = evaluate_cross_encoder(
        s_mod, s_tok, val_fit, test_3class, netsol_val, test_pools, val_pools, device=device, max_length=args.max_ce_len, seed=args.seed
    )
    all_models_metrics["resumeiq_minilm_reranker_v1"] = student_eval["test"]
    calibration_map["resumeiq-minilm-reranker-v1"] = {
        "temperature": student_eval["test"]["calibration_temperature"],
        "bias": student_eval["test"]["calibration_bias"],
    }
    del s_mod, s_tok
    _clear_cuda()
    _log_step(f"MiniLM student v1 metrics: {json.dumps(student_eval['test'])}")

    # ------------------------------------------------------------------
    # Stage 4: Meta-Ranker calibration & comparison
    # ------------------------------------------------------------------
    meta_out = args.output_root / "meta_ranker_weights.json"
    meta_payload = run_meta_ranker_stage(
        val_rows=val_fit,
        test_3class=test_3class,
        netsol_val=netsol_val,
        val_feats={
            "ce_v1": teacher_eval["val_scores"],
            "bi_v2": bi_v2_eval["val_scores"],
            "minilm_v1": student_eval["val_scores"],
        },
        test_feats={
            "ce_v1": teacher_eval["test_scores"],
            "bi_v2": bi_v2_eval["test_scores"],
            "minilm_v1": student_eval["test_scores"],
        },
        netsol_feats={
            "ce_v1": teacher_eval["netsol_scores"],
            "bi_v2": bi_v2_netsol,
            "minilm_v1": student_eval["netsol_scores"],
        },
        calibration_map=calibration_map,
        out_path=meta_out,
    )

    # Save full v4.0 report
    elapsed_sec = round(time.time() - _START_TIME, 1)
    report = {
        "pipeline_version": "4.0",
        "device": device,
        "gpu_count": gpu_count,
        "elapsed_seconds": elapsed_sec,
        "smoke_test": bool(args.smoke_test),
        "synthetic": bool(args.synthetic),
        "config": {
            "bi_base": args.bi_base,
            "ce_base": args.ce_base,
            "minilm_base": args.minilm_base,
            "epochs_teacher": args.epochs_teacher,
            "epochs_bi_pass1": args.epochs_bi_pass1,
            "epochs_bi_pass2": args.epochs_bi_pass2,
            "epochs_student": args.epochs_student,
            "teacher_lr": args.teacher_lr,
            "bi_lr_pass1": args.bi_lr_pass1,
            "bi_lr_pass2": args.bi_lr_pass2,
            "student_lr": args.student_lr,
            "max_ce_len": args.max_ce_len,
            "seed": args.seed,
        },
        "dataset_stats": splits["stats"],
        "hard_negative_mining": {
            "total_triplets": len(triplets),
            "breakdown": hn_counts,
            "teacher_extra_hard_negs": hard_extra_added,
            "bi_pass1_triplets": n_pass1_triplets,
            "bi_pass2_cosent_items": len(cosent_items),
            "bi_pass2_margin_items": len(margin_items),
        },
        "training_logs": {
            "teacher_ce": teacher_train_log,
            "bi_encoder_pass2": bi_pass2_log,
            "student_minilm": student_train_log,
        },
        "models": all_models_metrics,
        "calibration": calibration_map,
        "meta_ranker_summary": {
            "neural_blend_weights": meta_payload["neural_blend_weights"],
            "val_oof": meta_payload["meta_ranker_eval"]["val_oof"],
            "test": meta_payload["meta_ranker_eval"]["test"],
        },
    }
    metrics_out = args.output_root / "eval_v4_metrics.json"
    metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log_resources(f"COMPLETE in {elapsed_sec}s | Saved {metrics_out} and {meta_out}")


if __name__ == "__main__":
    main()
