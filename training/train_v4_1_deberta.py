"""ResumeIQ v4.1 Phase 2 — self-contained Kaggle T4 DeBERTa-v3-large LoRA Reranker.

Key upgrades over v4.0 (`BAAI/bge-reranker-base`, composite 0.7498):
  - Backbone: `microsoft/deberta-v3-large` (FP32 master weights + FP16 AMP autocast + GradScaler)
  - Parameter-efficient fine-tuning: LoRA (r=16, alpha=32, dropout=0.05) on query/key/value
    projections with `modules_to_save=["pooler", "classifier"]` + gradient checkpointing
  - Dynamic padding (rounded to multiple of 8) at max_length=768
  - Loss: label-smoothed (0.05) class-weighted BCE + batch-wise RankNet pairwise loss (0.25),
    with netsol continuous pairs and BM25+ mined hard negatives (weight=0.5)
  - Extended schedule: 6 epochs cosine decay + 10% warmup + early stopping (patience=2)
  - Sliding-window 2-chunk inference (head + tail, fixed JD header, 0.65*max + 0.35*mean)
  - Exact v4.0 parity on SHA-256 deduplication, JD-grouped val split (seed=42), 1v7 & 1v15
    BM25+ ranking pools, Platt calibration, and 4-suite evaluation metrics.

Outputs saved to `/kaggle/working/` (or `--output-dir`):
  - `deberta_v3_large_adapter/`   LoRA adapter + tokenizer + saved pooler/classifier head
  - `deberta_preds.npz`           Aligned logits, labels, and hashes for blending/meta-ranker
  - `deberta_v4_1_metrics.json`   Full 4-suite metrics, epoch history, Platt params, config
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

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


def _parse_version_tuple(ver: str) -> tuple[int, int]:
    nums = re.findall(r"\d+", ver or "")
    if not nums:
        return (0, 0)
    major = int(nums[0])
    minor = int(nums[1]) if len(nums) > 1 else 0
    return (major, minor)


def _ensure_dependencies(skip_install: bool = False) -> None:
    if skip_install:
        return

    required = [
        ("peft", "peft>=0.11.0", (0, 11)),
        ("datasets", "datasets>=2.18.0", (2, 18)),
        ("accelerate", "accelerate>=0.30.0", (0, 30)),
        ("rank_bm25", "rank-bm25>=0.2.2", (0, 2)),
        ("sklearn", "scikit-learn", (0, 0)),
        ("scipy", "scipy", (0, 0)),
        ("sentencepiece", "sentencepiece", (0, 0)),
        ("google.protobuf", "protobuf", (0, 0)),
        ("huggingface_hub", "huggingface-hub", (0, 0)),
    ]
    missing: list[str] = []
    for mod, pkg, min_ver in required:
        try:
            imported = __import__(mod, fromlist=["*"])
            if min_ver != (0, 0):
                cur_ver = _parse_version_tuple(str(getattr(imported, "__version__", "0.0")))
                if cur_ver < min_ver:
                    missing.append(pkg)
        except Exception:
            missing.append(pkg)

    if missing:
        _log_step(f"Installing missing dependencies: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

    # Kaggle images may bundle torchao 0.10.0 which breaks peft's auto-dispatcher (<0.16.0).
    try:
        import torchao

        if _parse_version_tuple(str(getattr(torchao, "__version__", "0.0"))) < (0, 16):
            _log_step(f"Removing incompatible torchao {getattr(torchao, '__version__', '?')} for peft compatibility...")
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
            for k in list(sys.modules):
                if k == "torchao" or k.startswith("torchao."):
                    sys.modules.pop(k, None)
    except Exception:
        pass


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


def _clear_cuda() -> None:
    try:
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Exact v4.0 hashing, text packing, dataset loading, and split construction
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
    """Pack JD so core requirements and skills survive Cross-Encoder window limits."""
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


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]{2,}", (text or "").lower())


def _format_deberta_train_pair(jd_raw: str, res_raw: str) -> tuple[str, str]:
    """Expanded budget for max_length=768 DeBERTa training."""
    return _pack_jd(jd_raw, 1400), _pack_resume(res_raw, 2200)


def _format_deberta_infer_pair(jd_raw: str, res_raw: str) -> tuple[str, str]:
    """Keep JD packed identically to training; pass full cleaned resume for 2-chunk sliding window."""
    return _pack_jd(jd_raw, 1400), _clean_text(res_raw, 5200)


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
    """Deterministic tiny synthetic splits matching train_v4_kaggle.py exactly."""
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
    """Build exact deterministic v4.0 splits with SHA-256 test dedup and JD-grouped val."""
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

        # JD-grouped validation split strictly disjoint from train JDs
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
# Exact v4.0 ranking pools & 4-suite evaluation metrics
# ---------------------------------------------------------------------------


@dataclass
class RankingPools:
    rand_1v7: list[tuple[int, list[int]]]
    hard_1v15: list[tuple[int, list[int]]]


def build_ranking_pools(rows: list[PairRow], seed: int = 42, max_queries: int = 100) -> RankingPools:
    """Build deterministic v3.0/v4.0-compatible 1v7 random & 1v15 BM25+ hard ranking pools."""
    import numpy as np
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
# BM25+ Hard-Negative Mining (strictly train-only, leak-free)
# ---------------------------------------------------------------------------


def mine_bm25_hard_negatives(
    train_fit: list[PairRow],
    netsol_train: list[PairRow],
    seed: int = 42,
    bm25_top_k: int = 25,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Mine cross-JD BM25+ lexical hard negatives strictly within train splits."""
    import numpy as np
    from rank_bm25 import BM25Plus

    _log_step("Mining BM25+ hard negatives strictly from train_fit + netsol_train...")
    rng = random.Random(seed)

    res_map: dict[str, PairRow] = {}
    pos_by_jd: dict[str, list[PairRow]] = {}
    forbidden_by_jd: dict[str, set[str]] = {}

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
            pos_by_jd.setdefault(r.jd_hash, []).append(r)
            forbidden_by_jd.setdefault(r.jd_hash, set()).add(r.res_hash)

    unique_res_rows = list(res_map.values())
    res_hashes = [r.res_hash for r in unique_res_rows]
    bm25_corpus = [_tokenize_bm25(r.res_bi) or ["empty"] for r in unique_res_rows]
    bm25 = BM25Plus(bm25_corpus) if unique_res_rows else None

    mined: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    if bm25 is not None:
        for jd_h, pos_list in pos_by_jd.items():
            jd_bi = pos_list[0].jd_bi
            jd_raw = pos_list[0].jd_raw
            forbidden = forbidden_by_jd.get(jd_h, set())
            bm_scores = np.asarray(bm25.get_scores(_tokenize_bm25(jd_bi) or ["empty"]), dtype=np.float32)
            bm_order = np.argsort(-bm_scores)
            cands = [
                unique_res_rows[int(idx)]
                for idx in bm_order[: max(bm25_top_k * 2, 40)]
                if res_hashes[int(idx)] not in forbidden
            ][:bm25_top_k]
            if not cands:
                continue
            for pos_r in pos_list:
                neg_r = rng.choice(cands[:10])
                if neg_r.res_hash == pos_r.res_hash:
                    continue
                key = (jd_h, neg_r.res_hash)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                mined.append({"jd_hash": jd_h, "jd_raw": jd_raw, "res_raw": neg_r.res_raw})

    counts = {"bm25_hard_unique_pairs": len(mined), "unique_pos_jds": len(pos_by_jd)}
    _log_step(f"Mined {len(mined)} unique BM25+ hard-negative pairs across {len(pos_by_jd)} positive JDs.")
    return mined, counts


# ---------------------------------------------------------------------------
# Tokenizer, dynamic padding, and 2-chunk sliding-window inference
# ---------------------------------------------------------------------------


def _load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        _log_step(f"Loaded fast tokenizer for {model_name}.")
        return tok
    except Exception as exc:
        _log_step(f"Fast tokenizer failed for {model_name} ({exc}); falling back to use_fast=False.")
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        _log_step(f"Loaded slow tokenizer for {model_name}.")
        return tok


def _pad_token_id(tokenizer) -> int:
    pid = getattr(tokenizer, "pad_token_id", None)
    return 0 if pid is None else int(pid)


def _uses_token_type_ids(tokenizer) -> bool:
    names = getattr(tokenizer, "model_input_names", None) or []
    return "token_type_ids" in names


def _pad_batch_tensors(
    encodings: list[dict[str, list[int]]],
    pad_id: int,
    max_length: int,
    round_to: int = 8,
    include_token_type_ids: bool = False,
) -> dict[str, Any]:
    """Dynamically pad a micro-batch to longest sequence rounded to a multiple of 8."""
    import torch

    longest = max(len(e["input_ids"]) for e in encodings)
    padded_len = min(max_length, max(1, ((longest + round_to - 1) // round_to) * round_to))
    bs = len(encodings)

    input_ids = torch.full((bs, padded_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, padded_len), dtype=torch.long)
    has_tt = include_token_type_ids and all("token_type_ids" in e for e in encodings)
    token_type_ids = torch.zeros((bs, padded_len), dtype=torch.long) if has_tt else None

    for i, e in enumerate(encodings):
        seq_len = min(len(e["input_ids"]), padded_len)
        input_ids[i, :seq_len] = torch.tensor(e["input_ids"][:seq_len], dtype=torch.long)
        attention_mask[i, :seq_len] = torch.tensor(e["attention_mask"][:seq_len], dtype=torch.long)
        if token_type_ids is not None:
            token_type_ids[i, :seq_len] = torch.tensor(e["token_type_ids"][:seq_len], dtype=torch.long)

    out: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
    if token_type_ids is not None:
        out["token_type_ids"] = token_type_ids
    return out


def _build_pair_encoding(
    tokenizer,
    jd_ids: list[int],
    res_ids: list[int],
    include_tt: bool,
) -> dict[str, list[int]]:
    """Build [CLS] jd [SEP] res [SEP] compatible with both transformers v4 and v5."""
    cls_id = getattr(tokenizer, "cls_token_id", None)
    if cls_id is None:
        cls_id = getattr(tokenizer, "bos_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if sep_id is None:
        sep_id = getattr(tokenizer, "eos_token_id", None)

    prefix = [cls_id] if cls_id is not None else []
    sep = [sep_id] if sep_id is not None else []
    seg_a = prefix + jd_ids + sep
    seg_b = res_ids + sep
    input_ids = seg_a + seg_b
    enc: dict[str, list[int]] = {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
    }
    if include_tt:
        enc["token_type_ids"] = [0] * len(seg_a) + [1] * len(seg_b)
    return enc


def _build_sliding_chunks(
    tokenizer,
    jd_text: str,
    res_text: str,
    max_length: int,
    include_tt: bool,
) -> list[dict[str, list[int]]]:
    """Return 1 chunk if (jd + res) fits in max_length, else 2 overlapping head+tail chunks."""
    if hasattr(tokenizer, "num_special_tokens_to_add"):
        n_special = int(tokenizer.num_special_tokens_to_add(pair=True))
    else:
        n_special = int(getattr(tokenizer, "cls_token_id", None) is not None) + 2 * int(
            getattr(tokenizer, "sep_token_id", None) is not None
        )
        n_special = max(n_special, 3)
    total_budget = max(8, max_length - n_special)

    jd_ids = tokenizer.encode(jd_text, add_special_tokens=False)
    res_ids = tokenizer.encode(res_text, add_special_tokens=False)

    if len(jd_ids) + len(res_ids) <= total_budget:
        return [_build_pair_encoding(tokenizer, jd_ids, res_ids, include_tt)]

    # Keep JD header fixed, capping only if JD consumes over half of the context window.
    max_jd = max(4, total_budget // 2)
    if len(jd_ids) > max_jd:
        jd_ids = jd_ids[:max_jd]
    res_budget = max(4, total_budget - len(jd_ids))

    if len(res_ids) <= res_budget:
        return [_build_pair_encoding(tokenizer, jd_ids, res_ids, include_tt)]

    head_res = res_ids[:res_budget]
    tail_res = res_ids[-res_budget:]
    return [
        _build_pair_encoding(tokenizer, jd_ids, head_res, include_tt),
        _build_pair_encoding(tokenizer, jd_ids, tail_res, include_tt),
    ]


def _predict_sliding_logits(
    model,
    tokenizer,
    pairs: list[tuple[str, str]],
    device: str,
    max_length: int = 768,
    batch_size: int = 16,
):
    """Deduplicated 2-chunk sliding-window inference: blend 0.65 * max + 0.35 * mean."""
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

    pad_id = _pad_token_id(tokenizer)
    include_tt = _uses_token_type_ids(tokenizer)

    # Tokenize & expand into 1 or 2 chunks per unique pair
    chunk_encs: list[dict[str, list[int]]] = []
    pair_chunk_ranges: list[tuple[int, int]] = []
    for jd, res in uniq_pairs:
        chunks = _build_sliding_chunks(tokenizer, jd, res, max_length=max_length, include_tt=include_tt)
        start = len(chunk_encs)
        chunk_encs.extend(chunks)
        pair_chunk_ranges.append((start, len(chunk_encs)))

    # Sort chunks by length to minimize dynamic padding waste during inference
    order = sorted(range(len(chunk_encs)), key=lambda i: len(chunk_encs[i]["input_ids"]))
    chunk_logits = np.zeros((len(chunk_encs),), dtype=np.float32)

    model.eval()
    use_amp = device == "cuda"
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            batch_encs = [chunk_encs[i] for i in batch_indices]
            tensors = _pad_batch_tensors(
                batch_encs,
                pad_id=pad_id,
                max_length=max_length,
                round_to=8,
                include_token_type_ids=include_tt,
            )
            tensors = {k: v.to(device) for k, v in tensors.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**tensors).logits.squeeze(-1)
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)
            vals = logits.float().cpu().numpy()
            for bi, v in zip(batch_indices, vals, strict=True):
                chunk_logits[bi] = float(v)

    uniq_scores = np.zeros((len(uniq_pairs),), dtype=np.float32)
    for pi, (s, e) in enumerate(pair_chunk_ranges):
        cvals = chunk_logits[s:e]
        if len(cvals) == 1:
            uniq_scores[pi] = cvals[0]
        else:
            uniq_scores[pi] = float(0.65 * np.max(cvals) + 0.35 * np.mean(cvals))

    return np.asarray(uniq_scores[idx_map], dtype=np.float32)


def _quick_val_composite(
    model,
    tokenizer,
    val_rows: list[PairRow],
    val_pools: RankingPools,
    device: str,
    max_length: int,
    batch_size: int,
) -> dict[str, float]:
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    val_pairs = [_format_deberta_infer_pair(r.jd_raw, r.res_raw) for r in val_rows]
    val_logits = _predict_sliding_logits(model, tokenizer, val_pairs, device, max_length, batch_size)
    y_val = np.asarray([r.label for r in val_rows], dtype=np.float64)
    bmask = np.isin(y_val, [0.0, 1.0])
    roc = float(roc_auc_score(y_val[bmask], val_logits[bmask])) if len(np.unique(y_val[bmask])) >= 2 else 0.5
    rho = _safe_corr(spearmanr, val_logits, y_val)

    pk: dict[tuple[int, int], tuple[str, str]] = {}
    for pos_i, cands in val_pools.hard_1v15:
        for ci in cands:
            pk[(pos_i, ci)] = _format_deberta_infer_pair(val_rows[pos_i].jd_raw, val_rows[ci].res_raw)
    keys = list(pk.keys())
    plogits = _predict_sliding_logits(model, tokenizer, [pk[k] for k in keys], device, max_length, batch_size)
    plook = {k: float(v) for k, v in zip(keys, plogits, strict=True)}
    r_hard = _score_pool_metrics(val_pools.hard_1v15, lambda p, c: plook[(p, c)])
    comp = 0.45 * roc + 0.35 * rho + 0.20 * r_hard["ndcg5"]
    return {
        "val_roc_auc": round(roc, 4),
        "val_ordinal_spearman": round(rho, 4),
        "val_hard_ndcg5": round(r_hard["ndcg5"], 4),
        "val_composite": round(comp, 4),
    }


def evaluate_full_4suite(
    model,
    tokenizer,
    val_rows: list[PairRow],
    test_3class: list[PairRow],
    netsol_val: list[PairRow],
    test_pools: RankingPools,
    val_pools: RankingPools | None = None,
    device: str = "cuda",
    max_length: int = 768,
    batch_size: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np

    val_pairs = [_format_deberta_infer_pair(r.jd_raw, r.res_raw) for r in val_rows]
    val_logits = _predict_sliding_logits(model, tokenizer, val_pairs, device, max_length, batch_size)
    v_bin = np.array([r.label in (0.0, 1.0) for r in val_rows])
    temp, bias = _fit_platt(val_logits[v_bin], [int(r.label) for r in val_rows if r.label in (0.0, 1.0)])

    test_pairs = [_format_deberta_infer_pair(r.jd_raw, r.res_raw) for r in test_3class]
    netsol_pairs = [_format_deberta_infer_pair(r.jd_raw, r.res_raw) for r in netsol_val]

    pool_pair_keys: dict[tuple[int, int], tuple[str, str]] = {}
    for pos_i, cands in test_pools.rand_1v7 + test_pools.hard_1v15:
        for ci in cands:
            pool_pair_keys[(pos_i, ci)] = _format_deberta_infer_pair(
                test_3class[pos_i].jd_raw, test_3class[ci].res_raw
            )
    pool_keys_list = list(pool_pair_keys.keys())
    pool_pairs_list = [pool_pair_keys[k] for k in pool_keys_list]

    all_pairs = test_pairs + netsol_pairs + pool_pairs_list
    all_logits = _predict_sliding_logits(model, tokenizer, all_pairs, device, max_length, batch_size)
    n_t = len(test_pairs)
    n_n = len(netsol_pairs)
    test_logits = all_logits[:n_t]
    netsol_logits = all_logits[n_t : n_t + n_n]
    pool_logits = all_logits[n_t + n_n :]
    pool_lookup = {k: float(v) for k, v in zip(pool_keys_list, pool_logits, strict=True)}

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
                val_pool_keys[(pos_i, ci)] = _format_deberta_infer_pair(
                    val_rows[pos_i].jd_raw, val_rows[ci].res_raw
                )
        vp_keys = list(val_pool_keys.keys())
        vp_logits = _predict_sliding_logits(
            model, tokenizer, [val_pool_keys[k] for k in vp_keys], device, max_length, batch_size
        )
        vp_lookup = {k: float(v) for k, v in zip(vp_keys, vp_logits, strict=True)}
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
        "val_logits": val_logits,
        "test_logits": test_logits,
        "netsol_logits": netsol_logits,
        "platt": {"temperature": round(temp, 6), "bias": round(bias, 6)},
    }


# ---------------------------------------------------------------------------
# LoRA model construction (FP32 master weights + safe module detection)
# ---------------------------------------------------------------------------


def _build_lora_model(
    model_name: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    device: str,
):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification

    # CRITICAL for DeBERTa-v3-large: keep master weights in FP32 and autocast forward to FP16.
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1,
        torch_dtype=torch.float32,
        ignore_mismatched_sizes=True,
    )
    base_model.config.use_cache = False

    # Enable gradient checkpointing safely before wrapping with LoRA.
    if hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        try:
            base_model.enable_input_require_grads()
        except Exception:
            pass

    leaf_names = {name.split(".")[-1] for name, _ in base_model.named_modules()}
    top_names = {name for name, _ in base_model.named_children()}

    preferred_targets = ["query_proj", "key_proj", "value_proj"]
    target_modules = [m for m in preferred_targets if m in leaf_names]
    if not target_modules:
        # Fallback for alternate architectures in local synthetic tests
        fallback_targets = [m for m in ("query", "key", "value", "q_proj", "k_proj", "v_proj") if m in leaf_names]
        if fallback_targets:
            target_modules = fallback_targets
            _log_step(f"Preferred LoRA target_modules not found; using fallback={target_modules}")
        else:
            raise ValueError(f"Could not locate attention projection modules in {model_name}.")

    modules_to_save = [m for m in ("pooler", "classifier") if m in top_names]
    if not modules_to_save:
        modules_to_save = [m for m in ("pooler", "classifier", "score") if m in leaf_names]

    _log_step(
        f"Applying LoRA (r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}) | "
        f"target_modules={target_modules} | modules_to_save={modules_to_save}"
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        modules_to_save=modules_to_save if modules_to_save else None,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()
    return model, target_modules, modules_to_save


def _compute_reranker_loss(
    logits_f32,
    labels,
    weights,
    label_smooth: float = 0.05,
    ranknet_weight: float = 0.25,
):
    """Label-smoothed class-weighted BCE + batch-wise RankNet pairwise loss (all in FP32)."""
    import torch.nn.functional as F

    # smooth=0.05 -> y_smooth = y * 0.90 + 0.05 (1.0->0.95, 0.5->0.50, 0.0->0.05)
    y_smooth = labels * (1.0 - 2.0 * label_smooth) + label_smooth
    bce_raw = F.binary_cross_entropy_with_logits(logits_f32, y_smooth, reduction="none")
    bce_loss = (bce_raw * weights).sum() / weights.sum().clamp_min(1e-6)

    pair_loss = logits_f32.new_tensor(0.0)
    if ranknet_weight > 0.0 and logits_f32.numel() >= 2:
        diff_y = labels.unsqueeze(1) - labels.unsqueeze(0)
        mask = diff_y > 0.15
        if mask.any():
            diff_l = logits_f32.unsqueeze(1) - logits_f32.unsqueeze(0)
            pair_loss = (F.softplus(-diff_l[mask]) * diff_y[mask]).mean()

    total_loss = bce_loss + ranknet_weight * pair_loss
    return total_loss, bce_loss, pair_loss


# ---------------------------------------------------------------------------
# Main training + evaluation pipeline
# ---------------------------------------------------------------------------


def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import torch
    from peft import PeftModel
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, get_cosine_schedule_with_warmup

    _set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "deberta_v3_large_adapter"
    preds_path = out_dir / "deberta_preds.npz"
    metrics_path = out_dir / "deberta_v4_1_metrics.json"

    _log_step(f"ResumeIQ v4.1 Phase 2 starting | device={device} | model={args.model_name} | out={out_dir}")
    _log_resources("Start")

    # 1. Exact v4.0 leak-free dataset splits & ranking pools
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

    max_q = 15 if args.smoke_test else 100
    test_pools = build_ranking_pools(test_3class, seed=args.seed, max_queries=max_q)
    val_pools = build_ranking_pools(val_fit, seed=args.seed + 7, max_queries=min(60, max_q))
    _log_step(
        f"Ranking pools ready | test_1v7={len(test_pools.rand_1v7)} | "
        f"test_1v15_hard={len(test_pools.hard_1v15)} | val_1v15_hard={len(val_pools.hard_1v15)}"
    )

    # 2. Mine BM25+ hard negatives strictly within train splits
    bm25_negs, hn_counts = mine_bm25_hard_negatives(
        train_fit=train_fit,
        netsol_train=netsol_train,
        seed=args.seed,
    )

    # 3. Assemble training items (class-weighted train_fit + netsol_train + BM25+ hard negs)
    n_pos = sum(1 for r in train_fit if r.label >= 0.75)
    n_neg = sum(1 for r in train_fit if r.label <= 0.25)
    w_pos = max(1.0, min(2.5, n_neg / max(n_pos, 1)))

    train_items: list[dict[str, Any]] = []
    for r in train_fit:
        jd_t, res_t = _format_deberta_train_pair(r.jd_raw, r.res_raw)
        train_items.append({"jd": jd_t, "res": res_t, "target": float(r.label), "weight": w_pos if r.label >= 0.75 else 1.0})
    for r in netsol_train:
        jd_t, res_t = _format_deberta_train_pair(r.jd_raw, r.res_raw)
        train_items.append({"jd": jd_t, "res": res_t, "target": float(r.label), "weight": float(args.netsol_weight)})
    for hn in bm25_negs:
        jd_t, res_t = _format_deberta_train_pair(hn["jd_raw"], hn["res_raw"])
        train_items.append({"jd": jd_t, "res": res_t, "target": 0.0, "weight": float(args.hn_weight)})

    _log_step(
        f"Training mix | total={len(train_items)} | train_fit={len(train_fit)} (w_pos={w_pos:.3f}) | "
        f"netsol_train={len(netsol_train)} (w={args.netsol_weight}) | "
        f"bm25_hard={len(bm25_negs)} (w={args.hn_weight})"
    )

    # 4. Load tokenizer & pre-tokenize training items once (major speedup if use_fast=False)
    tokenizer = _load_tokenizer(args.model_name)
    pad_id = _pad_token_id(tokenizer)
    include_tt = _uses_token_type_ids(tokenizer)

    _log_step(f"Pre-tokenizing {len(train_items)} training pairs (truncation=longest_first, max_length={args.max_length})...")
    pretokenized: list[dict[str, Any]] = []
    tok_chunk = 512
    for start in range(0, len(train_items), tok_chunk):
        sub = train_items[start : start + tok_chunk]
        enc = tokenizer(
            [x["jd"] for x in sub],
            [x["res"] for x in sub],
            truncation="longest_first",
            max_length=args.max_length,
            padding=False,
        )
        for i, x in enumerate(sub):
            item_enc: dict[str, Any] = {
                "input_ids": enc["input_ids"][i],
                "attention_mask": enc["attention_mask"][i],
                "label": float(x["target"]),
                "weight": float(x["weight"]),
            }
            if include_tt and "token_type_ids" in enc:
                item_enc["token_type_ids"] = enc["token_type_ids"][i]
            pretokenized.append(item_enc)

    class _EncodedPairDS(Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.rows[idx]

    def _collate_dynamic(batch: list[dict[str, Any]]) -> dict[str, Any]:
        padded = _pad_batch_tensors(
            batch,
            pad_id=pad_id,
            max_length=args.max_length,
            round_to=8,
            include_token_type_ids=include_tt,
        )
        padded["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
        padded["weights"] = torch.tensor([b["weight"] for b in batch], dtype=torch.float32)
        return padded

    loader = DataLoader(
        _EncodedPairDS(pretokenized),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=_collate_dynamic,
        num_workers=0,
    )

    # 5. Build FP32-master LoRA model + optimizer + cosine schedule + GradScaler
    model, target_modules, modules_to_save = _build_lora_model(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        device=device,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, (len(loader) + args.grad_accum - 1) // args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_steps * 0.10))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    _log_step(
        f"Starting training | epochs={args.epochs} | patience={args.patience} | "
        f"bs={args.batch_size}x{args.grad_accum} (eff={args.batch_size * args.grad_accum}) | "
        f"total_steps={total_steps} | warmup_steps={warmup_steps} | lr={args.lr} | "
        f"label_smooth={args.label_smooth} | ranknet_weight={args.ranknet_weight} | amp={use_amp}"
    )

    # 6. Training loop with early stopping on val_composite
    best_score = -1e9
    best_epoch_info: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    no_improve_epochs = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_total = 0.0
        run_bce = 0.0
        run_rn = 0.0
        n_batches = 0
        log_every = max(1, len(loader) // 4)

        for step, batch in enumerate(loader, start=1):
            labels = batch.pop("labels").to(device)
            weights = batch.pop("weights").to(device)
            fwd_kwargs = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**fwd_kwargs).logits.squeeze(-1)
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)

            # Compute ALL losses strictly in FP32 outside autocast
            logits_f32 = logits.float()
            loss, bce_loss, pair_loss = _compute_reranker_loss(
                logits_f32=logits_f32,
                labels=labels,
                weights=weights,
                label_smooth=args.label_smooth,
                ranknet_weight=args.ranknet_weight,
            )

            scaler.scale(loss / args.grad_accum).backward()
            run_total += float(loss.detach().cpu().item())
            run_bce += float(bce_loss.detach().cpu().item())
            run_rn += float(pair_loss.detach().cpu().item())
            n_batches += 1

            if step % args.grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % log_every == 0 or step == len(loader):
                cur_lr = float(scheduler.get_last_lr()[0])
                _log_step(
                    f"epoch {epoch}/{args.epochs} | step {step}/{len(loader)} | "
                    f"loss={run_total / n_batches:.4f} (bce={run_bce / n_batches:.4f}, "
                    f"rn={run_rn / n_batches:.4f}) | lr={cur_lr:.2e}"
                )

        val_stat = _quick_val_composite(
            model=model,
            tokenizer=tokenizer,
            val_rows=val_fit,
            val_pools=val_pools,
            device=device,
            max_length=args.max_length,
            batch_size=args.eval_batch_size,
        )
        ep_sec = round(time.time() - ep_t0, 1)
        ep_info = {
            "epoch": epoch,
            "train_loss": round(run_total / max(1, n_batches), 4),
            "bce_loss": round(run_bce / max(1, n_batches), 4),
            "ranknet_loss": round(run_rn / max(1, n_batches), 4),
            "lr_end": round(float(scheduler.get_last_lr()[0]), 8),
            "epoch_seconds": ep_sec,
            **val_stat,
        }
        history.append(ep_info)

        if val_stat["val_composite"] > best_score:
            best_score = val_stat["val_composite"]
            best_epoch_info = ep_info
            no_improve_epochs = 0
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            _log_step(f"Epoch {epoch}/{args.epochs} [BEST] | {ep_info}")
        else:
            no_improve_epochs += 1
            _log_step(f"Epoch {epoch}/{args.epochs} [no_improve={no_improve_epochs}/{args.patience}] | {ep_info}")
            if no_improve_epochs >= args.patience:
                _log_step(f"Early stopping triggered at epoch {epoch} (best epoch={best_epoch_info.get('epoch')}).")
                break

    del model, optimizer, scheduler, scaler
    _clear_cuda()
    _log_resources("Post-Train")

    # 7. Reload best saved LoRA adapter from disk to validate artifact & score final suites
    _log_step(f"Reloading best LoRA adapter from {adapter_dir} for full 4-suite sliding-window evaluation...")
    base_eval = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
        torch_dtype=torch.float32,
        ignore_mismatched_sizes=True,
    )
    eval_model = PeftModel.from_pretrained(base_eval, str(adapter_dir)).to(device)
    eval_model.eval()

    eval_out = evaluate_full_4suite(
        model=eval_model,
        tokenizer=tokenizer,
        val_rows=val_fit,
        test_3class=test_3class,
        netsol_val=netsol_val,
        test_pools=test_pools,
        val_pools=val_pools,
        device=device,
        max_length=args.max_length,
        batch_size=args.eval_batch_size,
        seed=args.seed,
    )

    _log_step("Scoring train_fit logits with best adapter (for blending / OOF calibration)...")
    train_pairs = [_format_deberta_infer_pair(r.jd_raw, r.res_raw) for r in train_fit]
    train_logits = _predict_sliding_logits(
        eval_model,
        tokenizer,
        train_pairs,
        device=device,
        max_length=args.max_length,
        batch_size=args.eval_batch_size,
    )

    del eval_model, base_eval
    _clear_cuda()

    # 8. Save aligned predictions (.npz)
    np.savez_compressed(
        str(preds_path),
        val_logits=np.asarray(eval_out["val_logits"], dtype=np.float32),
        test_logits=np.asarray(eval_out["test_logits"], dtype=np.float32),
        netsol_logits=np.asarray(eval_out["netsol_logits"], dtype=np.float32),
        train_logits=np.asarray(train_logits, dtype=np.float32),
        val_labels=np.asarray([r.label for r in val_fit], dtype=np.float32),
        test_labels=np.asarray([r.label for r in test_3class], dtype=np.float32),
        netsol_labels=np.asarray([r.label for r in netsol_val], dtype=np.float32),
        train_labels=np.asarray([r.label for r in train_fit], dtype=np.float32),
        val_jd_hashes=np.asarray([r.jd_hash for r in val_fit], dtype="<U64"),
        test_jd_hashes=np.asarray([r.jd_hash for r in test_3class], dtype="<U64"),
        train_jd_hashes=np.asarray([r.jd_hash for r in train_fit], dtype="<U64"),
        val_pair_hashes=np.asarray([r.p_hash for r in val_fit], dtype="<U64"),
        test_pair_hashes=np.asarray([r.p_hash for r in test_3class], dtype="<U64"),
        netsol_pair_hashes=np.asarray([r.p_hash for r in netsol_val], dtype="<U64"),
    )

    runtime_sec = round(time.time() - _START_TIME, 2)
    payload: dict[str, Any] = {
        "phase": "v4.1-phase2-deberta-v3-large-lora",
        "model_name": args.model_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": runtime_sec,
        "device": device,
        "config": {
            "seed": args.seed,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "eval_batch_size": args.eval_batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "patience": args.patience,
            "warmup_ratio": 0.10,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": target_modules,
            "modules_to_save": modules_to_save,
            "label_smooth": args.label_smooth,
            "ranknet_weight": args.ranknet_weight,
            "hn_weight": args.hn_weight,
            "netsol_weight": args.netsol_weight,
            "sliding_window_blend": {"max": 0.65, "mean": 0.35},
            "master_weight_dtype": "float32",
            "autocast_dtype": "float16" if use_amp else "none",
            "synthetic": args.synthetic,
            "smoke_test": args.smoke_test,
        },
        "split_stats": splits["stats"],
        "hn_counts": hn_counts,
        "best_epoch": best_epoch_info,
        "epoch_history": history,
        "platt": eval_out["platt"],
        "test_metrics": eval_out["test"],
        "val_metrics": eval_out["val"],
        "v4_0_baseline_composite": 0.7498,
        "delta_vs_v4_0_composite": round(eval_out["test"]["composite_score"] - 0.7498, 4),
        "artifacts": {
            "adapter_dir": str(adapter_dir),
            "preds_npz": str(preds_path),
            "metrics_json": str(metrics_path),
            "preds_shapes": {
                "val_logits": len(eval_out["val_logits"]),
                "test_logits": len(eval_out["test_logits"]),
                "netsol_logits": len(eval_out["netsol_logits"]),
                "train_logits": len(train_logits),
            },
        },
    }

    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _log_step(f"Saved adapter -> {adapter_dir}")
    _log_step(f"Saved preds   -> {preds_path}")
    _log_step(f"Saved metrics -> {metrics_path}")
    _log_step(f"FINAL TEST METRICS: {json.dumps(eval_out['test'])}")
    return payload


def _parse_args() -> argparse.Namespace:
    default_out = "/kaggle/working" if os.path.exists("/kaggle/working") else "./outputs_v4_1_deberta"
    p = argparse.ArgumentParser(description="ResumeIQ v4.1 Phase 2: DeBERTa-v3-large LoRA Reranker")
    p.add_argument("--model-name", type=str, default="microsoft/deberta-v3-large")
    p.add_argument("--output-dir", type=str, default=default_out)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--label-smooth", type=float, default=0.05)
    p.add_argument("--ranknet-weight", type=float, default=0.25)
    p.add_argument("--hn-weight", type=float, default=0.5)
    p.add_argument("--netsol-weight", type=float, default=1.2)
    p.add_argument("--max-train-rows", type=int, default=None)
    p.add_argument("--max-test-rows", type=int, default=None)
    p.add_argument("--max-netsol-rows", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true", help="Run a minimal 1-epoch smoke test.")
    p.add_argument("--synthetic", action="store_true", help="Use deterministic offline synthetic splits.")
    p.add_argument("--skip-pip", action="store_true", help="Skip auto-installing Python dependencies.")
    args = p.parse_args()

    if args.smoke_test:
        args.epochs = min(args.epochs, 1)
        if not args.synthetic:
            args.max_train_rows = args.max_train_rows or 120
            args.max_test_rows = args.max_test_rows or 80
            args.max_netsol_rows = args.max_netsol_rows or 40
    return args


def main() -> None:
    args = _parse_args()
    _ensure_dependencies(skip_install=args.skip_pip)
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
