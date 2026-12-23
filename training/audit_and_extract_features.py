"""Phase 0 & Phase 1 for ResumeIQ v4.1: Label-Noise Audit & Tabular Feature Extraction.

Runs fast locally (CPU/GPU) on the exact SHA-256 deduplicated v4.0 splits so we:
  1. Measure duplicate/near-duplicate label noise ceiling & length truncation rates.
  2. Extract 17 fast domain-agnostic tabular features for every (jd, res) pair
     in train_fit, val_fit, test_3class, and netsol_val -> `data/v4_1_tabular_features.npz`.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Plus
from sklearn.feature_extraction.text import TfidfVectorizer

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import train_v4_kaggle as v4  # noqa: E402

_YEARS_REQ_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\+|-\s*\d+)?\s*years?\s+(?:of\s+)?(?:relevant\s+|work\s+|professional\s+)?experience", re.I)
_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2}|present|current|now)\b", re.I)
_METRIC_RE = re.compile(r"(?:\b\d+(?:\.\d+)?%|[$₹€£]\s*\d+(?:\.\d+)?[kKmMbB]?|\b\d+(?:\.\d+)?x\b|\b\d[\d,]*\+?\s*(?:users|clients|records|samples|requests|ms|hours|days)\b)", re.I)
_TOKEN_RE = re.compile(r"[a-z0-9\+\#\.]{2,}")
_TECH_LIKE_RE = re.compile(r"\b(?:[A-Z]{2,}|[A-Za-z]+[+#\.][A-Za-z0-9+#]*|python|sql|java|javascript|typescript|react|node|aws|azure|gcp|docker|kubernetes|pytorch|tensorflow|scikit|pandas|numpy|fastapi|flask|django|excel|tableau|power\s*bi|salesforce|autocad|solidworks|ansys|sap|oracle|linux|git|rest|graphql|spark|hadoop|airflow|kafka|redis|postgres|mysql|mongodb)\b", re.I)
_SECTION_RE = re.compile(r"\b(?:experience|education|skills|projects|certifications|summary|objective|achievements|publications|internships?)\b", re.I)
_STOP = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "have", "has", "will", "you", "your", "our", "all", "not", "but", "can", "who", "more", "about"}

_DEGREE_MAP = [
    (4, re.compile(r"\b(?:ph\.?\s*d|doctorate|doctoral)\b", re.I)),
    (3, re.compile(r"\b(?:m\.?\s*tech|m\.?\s*s\.?|m\.?\s*sc|mba|mca|master(?:'s|\s+of))\b", re.I)),
    (2, re.compile(r"\b(?:b\.?\s*tech|b\.?\s*e\.?|b\.?\s*s\.?|b\.?\s*sc|bba|bca|bachelor(?:'s|\s+of)?)\b", re.I)),
    (1, re.compile(r"\b(?:diploma|associate\s+degree)\b", re.I)),
]


def _degree_rank(text: str) -> float:
    for rank, pat in _DEGREE_MAP:
        if pat.search(text):
            return float(rank)
    return 0.0


def _est_cand_years(text: str) -> float:
    m_exp = _YEARS_REQ_RE.search(text)
    if m_exp:
        val = float(m_exp.group(1))
        if 0.0 <= val <= 40.0:
            return val
    spans = []
    for m in _YEAR_RANGE_RE.finditer(text):
        sy = int(m.group(1))
        ey = 2026 if m.group(2).lower() in {"present", "current", "now"} else int(m.group(2))
        if 1985 <= sy <= ey <= 2026 and (ey - sy) <= 35:
            spans.append((sy, ey))
    if not spans:
        return 0.0
    spans.sort()
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return float(sum(e - s for s, e in merged))


def _toks(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


def _extract_pair_features(rows: list, word_vec: TfidfVectorizer, char_vec: TfidfVectorizer) -> np.ndarray:
    jds = [r.jd_raw for r in rows]
    ress = [r.res_raw for r in rows]

    w_jd = word_vec.transform(jds)
    w_res = word_vec.transform(ress)
    word_cos = np.asarray(w_jd.multiply(w_res).sum(axis=1)).ravel()

    c_jd = char_vec.transform(jds)
    c_res = char_vec.transform(ress)
    char_cos = np.asarray(c_jd.multiply(c_res).sum(axis=1)).ravel()

    # Build BM25Plus per-split corpus over resumes for lexical retrieval score
    res_tok_corpus = [_toks(t) for t in ress]
    bm25 = BM25Plus(res_tok_corpus) if res_tok_corpus else None

    feats = np.zeros((len(rows), 17), dtype=np.float32)
    for i, r in enumerate(rows):
        jd, res = r.jd_raw, r.res_raw
        jd_toks = _toks(jd)
        res_toks_set = set(res_tok_corpus[i])
        jd_set = set(jd_toks)
        tok_overlap = len(jd_set & res_toks_set) / max(1, len(jd_set))

        jd_tech = {m.group(0).lower() for m in _TECH_LIKE_RE.finditer(jd)}
        res_tech = {m.group(0).lower() for m in _TECH_LIKE_RE.finditer(res)}
        tech_recall = len(jd_tech & res_tech) / max(1, len(jd_tech)) if jd_tech else tok_overlap
        tech_jaccard = len(jd_tech & res_tech) / max(1, len(jd_tech | res_tech)) if (jd_tech or res_tech) else 0.0

        m_req = _YEARS_REQ_RE.search(jd)
        jd_yrs = float(m_req.group(1)) if m_req else 0.0
        jd_yrs = min(jd_yrs, 20.0)
        cand_yrs = min(_est_cand_years(res), 30.0)
        yrs_gap = cand_yrs - jd_yrs
        meets_yrs = 1.0 if (jd_yrs == 0.0 or cand_yrs >= jd_yrs) else 0.0

        deg_req = _degree_rank(jd)
        deg_cand = _degree_rank(res)
        deg_gap = deg_cand - deg_req

        jd_len = len(jd)
        res_len = len(res)
        len_ratio = min(res_len / max(1, jd_len), 10.0)
        n_metrics = min(float(len(_METRIC_RE.findall(res))), 25.0)
        n_sections = float(len({m.group(0).lower() for m in _SECTION_RE.finditer(res)}))

        # Rough BM25 score of this resume against its JD
        bm_val = 0.0
        if bm25 is not None and jd_toks:
            raw_b = float(bm25.get_batch_scores(jd_toks, [i])[0])
            bm_val = max(0.0, raw_b / max(1.0, len(jd_toks) * 2.5))

        feats[i] = [
            bm_val,
            float(word_cos[i]),
            float(char_cos[i]),
            tok_overlap,
            tech_recall,
            tech_jaccard,
            jd_yrs,
            cand_yrs,
            yrs_gap,
            meets_yrs,
            deg_req,
            deg_cand,
            deg_gap,
            len_ratio,
            float(jd_len) / 1000.0,
            float(res_len) / 1000.0,
            n_metrics + 0.1 * n_sections,
        ]
    return feats


FEATURE_NAMES = [
    "bm25_norm",
    "tfidf_word_cos",
    "tfidf_char_cos",
    "tok_overlap",
    "tech_recall",
    "tech_jaccard",
    "jd_years_req",
    "cand_years_est",
    "years_gap",
    "meets_years",
    "degree_req",
    "degree_cand",
    "degree_gap",
    "len_ratio",
    "jd_kchars",
    "res_kchars",
    "metrics_and_sections",
]


def main() -> None:
    load_dotenv()
    project_root = _SCRIPT_DIR.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    splits = v4.build_splits(seed=42)
    train_fit = splits["train_fit"]
    val_fit = splits["val_fit"]
    test_3class = splits["test_3class"]
    netsol_val = splits["netsol_val"]

    # Phase 0: Exact/Length Truncation & Label-Noise Audit
    all_raw = train_fit + val_fit + test_3class
    by_pair_hash: dict[str, list[float]] = defaultdict(list)
    for r in all_raw:
        by_pair_hash[f"{r.jd_hash}:{v4._text_hash(r.res_raw)}"].append(r.label)
    conflicting = sum(1 for labels in by_pair_hash.values() if len(set(labels)) > 1)

    est_tokens_test = [int((len(r.jd_raw) + len(r.res_raw)) / 4.0) for r in test_3class]
    pct_over_512 = round(100.0 * sum(1 for t in est_tokens_test if t > 512) / max(1, len(est_tokens_test)), 1)
    pct_over_768 = round(100.0 * sum(1 for t in est_tokens_test if t > 768) / max(1, len(est_tokens_test)), 1)
    pct_over_1024 = round(100.0 * sum(1 for t in est_tokens_test if t > 1024) / max(1, len(est_tokens_test)), 1)

    # Fit TF-IDF strictly on TRAIN split only (zero test leakage!)
    train_corpus = [r.jd_raw for r in train_fit] + [r.res_raw for r in train_fit]
    word_vec = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    word_vec.fit(train_corpus)
    char_vec = TfidfVectorizer(max_features=20_000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    char_vec.fit(train_corpus)

    train_X = _extract_pair_features(train_fit, word_vec, char_vec)
    val_X = _extract_pair_features(val_fit, word_vec, char_vec)
    test_X = _extract_pair_features(test_3class, word_vec, char_vec)
    netsol_X = _extract_pair_features(netsol_val, word_vec, char_vec)

    # Train standalone tabular LightGBM/Logistic baseline to see pure tabular signal!
    from sklearn.metrics import roc_auc_score

    y_train = np.array([r.label for r in train_fit], dtype=np.float32)
    y_val = np.array([r.label for r in val_fit], dtype=np.float32)
    y_test = np.array([r.label for r in test_3class], dtype=np.float32)
    y_netsol = np.array([r.label for r in netsol_val], dtype=np.float32)

    test_bin_mask = (y_test == 0.0) | (y_test == 1.0)
    tabular_auc = None
    try:
        import lightgbm as lgb

        clf = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.04, num_leaves=15, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
        clf.fit(train_X, y_train)
        pred_t = clf.predict(test_X)
        tabular_auc = round(float(roc_auc_score(y_test[test_bin_mask], pred_t[test_bin_mask])), 4)
    except Exception as exc:
        print(f"Tabular LGB skipped: {exc}")

    np.savez_compressed(
        data_dir / "v4_1_tabular_features.npz",
        feature_names=np.array(FEATURE_NAMES),
        train_X=train_X,
        train_y=y_train,
        train_jd_hashes=np.array([r.jd_hash for r in train_fit]),
        val_X=val_X,
        val_y=y_val,
        val_jd_hashes=np.array([r.jd_hash for r in val_fit]),
        test_X=test_X,
        test_y=y_test,
        test_jd_hashes=np.array([r.jd_hash for r in test_3class]),
        netsol_X=netsol_X,
        netsol_y=y_netsol,
    )

    audit = {
        "unique_pairs": len(by_pair_hash),
        "conflicting_duplicate_pairs": conflicting,
        "test_est_tokens_median": int(np.median(est_tokens_test)),
        "test_est_tokens_p90": int(np.percentile(est_tokens_test, 90)),
        "test_pct_truncated_at_512": pct_over_512,
        "test_pct_truncated_at_768": pct_over_768,
        "test_pct_truncated_at_1024": pct_over_1024,
        "pure_tabular_lgb_roc_auc": tabular_auc,
        "feature_count": len(FEATURE_NAMES),
    }
    (data_dir / "v4_1_label_noise_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
