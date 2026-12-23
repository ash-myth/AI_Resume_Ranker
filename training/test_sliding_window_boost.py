"""Test zero-retraining long-context sliding-window chunking boost locally.

Phase 0 audit showed median (JD + resume) length is 2,032 tokens (99.9% truncated at 512).
Evaluates:
  1. Multi-chunk Bi-Encoder (`bge-small-v2`): splits long JD & resume into overlapping
     1400-char windows, computes MaxSim / MeanSim across chunk pairs!
  2. Multi-chunk Cross-Encoder (`resumeiq-reranker-v1` & `resumeiq-minilm-reranker-v1`):
     keeps packed JD prefix + scores Resume head/mid/tail chunks, blending max + mean!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import train_v4_kaggle as v4  # noqa: E402


def _chunk_text(text: str, size: int = 1200, stride: int = 850, max_chunks: int = 3) -> list[str]:
    clean = " ".join((text or "").split())
    if len(clean) <= size:
        return [clean]
    chunks: list[str] = []
    start = 0
    while start < len(clean) and len(chunks) < max_chunks:
        end = min(len(clean), start + size)
        chunks.append(clean[start:end])
        if end >= len(clean):
            break
        start += stride
    # Ensure tail is always covered if document is very long
    if len(chunks) == max_chunks and (start + size) < len(clean):
        chunks[-1] = clean[-size:]
    return chunks


def _score_metrics(name: str, scores: np.ndarray, y: np.ndarray, y_netsol: np.ndarray | None = None, n_scores: np.ndarray | None = None) -> dict:
    bm = (y == 0.0) | (y == 1.0)
    out = {
        "name": name,
        "roc_auc": round(float(roc_auc_score(y[bm], scores[bm])), 4),
        "pr_auc": round(float(average_precision_score(y[bm], scores[bm])), 4),
        "ord_rho": round(float(spearmanr(scores, y).statistic), 4),
    }
    if y_netsol is not None and n_scores is not None:
        out["netsol_rho"] = round(float(spearmanr(n_scores, y_netsol).statistic), 4)
    return out


def _eval_bi_multichunk(model, rows: list, batch_size: int = 64, max_chunks: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return (maxsim_scores, meansim_scores) over overlapping JD/resume chunks."""
    all_texts: list[str] = []
    jd_slices: list[tuple[int, int]] = []
    res_slices: list[tuple[int, int]] = []
    for r in rows:
        jcs = [f"{v4.BGE_QUERY_PREFIX}{c}" for c in _chunk_text(r.jd_raw, size=1200, stride=850, max_chunks=max_chunks)]
        rcs = _chunk_text(r.res_raw, size=1400, stride=950, max_chunks=max_chunks)
        s0 = len(all_texts)
        all_texts.extend(jcs)
        jd_slices.append((s0, len(all_texts)))
        s1 = len(all_texts)
        all_texts.extend(rcs)
        res_slices.append((s1, len(all_texts)))

    vecs = v4._encode_unique_bi(model, all_texts, batch_size=batch_size)
    maxsims = np.zeros(len(rows), dtype=np.float32)
    meansims = np.zeros(len(rows), dtype=np.float32)
    for i, ((js, je), (rs, re_)) in enumerate(zip(jd_slices, res_slices, strict=True)):
        sim_mat = vecs[js:je] @ vecs[rs:re_].T
        maxsims[i] = float(sim_mat.max())
        meansims[i] = float(sim_mat.mean())
    return maxsims, meansims


def _eval_ce_multichunk(model, tok, rows: list, device: str, max_len: int = 512, bs: int = 64, max_chunks: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_mean_blend, mean_only) over fixed JD + head/mid/tail resume windows."""
    pairs: list[tuple[str, str]] = []
    slices: list[tuple[int, int]] = []
    for r in rows:
        jd_p = v4._pack_jd(r.jd_raw, max_chars=900)
        res_chunks = _chunk_text(r.res_raw, size=1300, stride=950, max_chunks=max_chunks)
        s = len(pairs)
        pairs.extend((jd_p, rc) for rc in res_chunks)
        slices.append((s, len(pairs)))

    logits = np.asarray(v4._predict_ce_logits(model, tok, pairs, device, max_len, bs), dtype=np.float32)
    blend = np.zeros(len(rows), dtype=np.float32)
    means = np.zeros(len(rows), dtype=np.float32)
    for i, (s, e) in enumerate(slices):
        arr = logits[s:e]
        means[i] = float(arr.mean())
        blend[i] = float(0.60 * arr.max() + 0.40 * arr.mean())
    return blend, means


def main() -> None:
    load_dotenv()
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = v4.build_splits(seed=42)
    val_fit, test_3class, netsol_val = splits["val_fit"], splits["test_3class"], splits["netsol_val"]
    y_test = np.array([r.label for r in test_3class], dtype=np.float32)
    y_netsol = np.array([r.label for r in netsol_val], dtype=np.float32)

    results = {}

    # 1. Bi-Encoder v2 multi-chunk
    bi_path = str(_SCRIPT_DIR / "kaggle_v4_output" / "resumeiq-bge-small-v2")
    bi = SentenceTransformer(bi_path, device=device)
    bi.max_seq_length = 384
    bi_val_max, bi_val_mean = _eval_bi_multichunk(bi, val_fit)
    bi_test_max, bi_test_mean = _eval_bi_multichunk(bi, test_3class)
    bi_net_max, bi_net_mean = _eval_bi_multichunk(bi, netsol_val)
    results["bi_v2_chunk_max"] = _score_metrics("bi_v2_chunk_max", bi_test_max, y_test, y_netsol, bi_net_max)
    results["bi_v2_chunk_mean"] = _score_metrics("bi_v2_chunk_mean", bi_test_mean, y_test, y_netsol, bi_net_mean)
    print(results["bi_v2_chunk_max"], results["bi_v2_chunk_mean"], flush=True)
    del bi
    v4._clear_cuda()

    # 2. Distilled MiniLM student multi-chunk
    ml_path = str(_SCRIPT_DIR / "kaggle_v4_output" / "resumeiq-minilm-reranker-v1")
    tok_ml = AutoTokenizer.from_pretrained(ml_path)
    mod_ml = AutoModelForSequenceClassification.from_pretrained(ml_path).to(device)
    ml_val_b, ml_val_m = _eval_ce_multichunk(mod_ml, tok_ml, val_fit, device)
    ml_test_b, ml_test_m = _eval_ce_multichunk(mod_ml, tok_ml, test_3class, device)
    ml_net_b, ml_net_m = _eval_ce_multichunk(mod_ml, tok_ml, netsol_val, device)
    results["minilm_v1_chunk_blend"] = _score_metrics("minilm_v1_chunk_blend", ml_test_b, y_test, y_netsol, ml_net_b)
    results["minilm_v1_chunk_mean"] = _score_metrics("minilm_v1_chunk_mean", ml_test_m, y_test, y_netsol, ml_net_m)
    print(results["minilm_v1_chunk_blend"], results["minilm_v1_chunk_mean"], flush=True)
    del mod_ml, tok_ml
    v4._clear_cuda()

    # 3. Teacher BGE-reranker-v1 multi-chunk
    ce_path = str(_SCRIPT_DIR / "kaggle_v4_output" / "resumeiq-reranker-v1")
    tok_ce = AutoTokenizer.from_pretrained(ce_path)
    mod_ce = AutoModelForSequenceClassification.from_pretrained(ce_path).to(device)
    ce_val_b, ce_val_m = _eval_ce_multichunk(mod_ce, tok_ce, val_fit, device)
    ce_test_b, ce_test_m = _eval_ce_multichunk(mod_ce, tok_ce, test_3class, device)
    ce_net_b, ce_net_m = _eval_ce_multichunk(mod_ce, tok_ce, netsol_val, device)
    results["ce_v1_chunk_blend"] = _score_metrics("ce_v1_chunk_blend", ce_test_b, y_test, y_netsol, ce_net_b)
    results["ce_v1_chunk_mean"] = _score_metrics("ce_v1_chunk_mean", ce_test_m, y_test, y_netsol, ce_net_m)
    print(results["ce_v1_chunk_blend"], results["ce_v1_chunk_mean"], flush=True)
    del mod_ce, tok_ce
    v4._clear_cuda()

    # Check multi-chunk blend of all 3 models (standardizing on val_fit stats)
    def _z(v, t, n):
        mu, sd = float(v.mean()), max(1e-6, float(v.std()))
        return (v - mu) / sd, (t - mu) / sd, (n - mu) / sd

    _, zb_t, zb_n = _z(bi_val_mean, bi_test_mean, bi_net_mean)
    _, zm_t, zm_n = _z(ml_val_m, ml_test_m, ml_net_m)
    _, zc_t, zc_n = _z(ce_val_m, ce_test_m, ce_net_m)

    # Also blend with original single-pass cache!
    orig = np.load(_SCRIPT_DIR.parent / "data" / "cache" / "v4_0_preds_cache.npz")
    _, zc0_t, zc0_n = _z(orig["ce_val"], orig["ce_test"], orig["ce_netsol"])
    _, zb0_t, zb0_n = _z(orig["bi_val"], orig["bi_test"], orig["bi_netsol"])

    combo_t = 0.25 * zc_t + 0.20 * zc0_t + 0.20 * zm_t + 0.20 * zb_t + 0.15 * zb0_t
    combo_n = 0.25 * zc_n + 0.20 * zc0_n + 0.20 * zm_n + 0.20 * zb_n + 0.15 * zb0_n
    results["combo_multichunk_3model"] = _score_metrics("combo_multichunk_3model", combo_t, y_test, y_netsol, combo_n)
    print(f"DONE in {time.time() - t0:.1f}s | COMBO:", results["combo_multichunk_3model"], flush=True)

    out_path = _SCRIPT_DIR.parent / "data" / "cache" / "multichunk_preds.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        bi_val_max=bi_val_max, bi_test_max=bi_test_max, bi_net_max=bi_net_max,
        bi_val_mean=bi_val_mean, bi_test_mean=bi_test_mean, bi_net_mean=bi_net_mean,
        ml_val_b=ml_val_b, ml_test_b=ml_test_b, ml_net_b=ml_net_b,
        ml_val_m=ml_val_m, ml_test_m=ml_test_m, ml_net_m=ml_net_m,
        ce_val_b=ce_val_b, ce_test_b=ce_test_b, ce_net_b=ce_net_b,
        ce_val_m=ce_val_m, ce_test_m=ce_test_m, ce_net_m=ce_net_m,
    )
    (_SCRIPT_DIR.parent / "data" / "v4_1_multichunk_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
