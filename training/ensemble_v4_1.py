"""Phase 5 for ResumeIQ v4.1: Multi-Family Super-Ensemble & Multi-Modal Stacker.

Combines ALL available leak-free prediction arrays on identical SHA-256 splits:
  - `bge_small_v2` (Bi-Encoder, 384-dim, 5,549 mined hard triplets)
  - `reranker_v1` (XLM-R-base Cross-Encoder, 512 tok, ECE=0.044)
  - `deberta_v3_large` (LoRA, 768 tok, sliding-window 2-chunk) [if present]
  - `qwen2_5_3b_qlora` (4-bit NF4 causal LLM, 1024 tok)       [if present]
  - 17 domain-agnostic tabular features (`data/v4_1_tabular_features.npz`)

Compares Rank-Average, Weighted Simplex Blend, Ridge, Logistic, and LightGBM
using strict JD-grouped 5-fold GroupKFold OOF, saves `data/eval_v4_1_metrics.json`,
`data/super_teacher_probs.npz` (for Phase 6 MiniLM distillation), and optionally
updates `data/meta_ranker_weights.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from scipy.optimize import minimize
from scipy.stats import kendalltau, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import train_v4_kaggle as v4  # noqa: E402


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_platt(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    mask = (y == 0.0) | (y == 1.0)
    s, y = s[mask], y[mask]
    if len(y) < 10 or len(np.unique(y)) < 2:
        return 1.0, 0.0

    def _nll(params: np.ndarray) -> float:
        a, b = params
        p = np.clip(_sigmoid(a * s + b), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(_nll, x0=np.array([1.0, 0.0]), method="BFGS")
    a, b = float(res.x[0]), float(res.x[1])
    if abs(a) < 1e-4:
        return 1.0, 0.0
    temp = float(np.clip(1.0 / max(a, 1e-4), 0.05, 25.0))
    bias = float(b / max(a, 1e-4))
    return temp, bias


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    mask = (labels == 0.0) | (labels == 1.0)
    p = np.clip(probs[mask], 0.0, 1.0)
    y = labels[mask]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if not np.any(in_bin):
            continue
        ece += (in_bin.sum() / len(y)) * abs(float(p[in_bin].mean()) - float(y[in_bin].mean()))
    return round(float(ece), 4)


def _eval_array(name: str, val_p: np.ndarray, test_p: np.ndarray, y_val: np.ndarray, y_test: np.ndarray, netsol_p: np.ndarray | None = None, y_netsol: np.ndarray | None = None) -> dict[str, Any]:
    val_bin = (y_val == 0.0) | (y_val == 1.0)
    test_bin = (y_test == 0.0) | (y_test == 1.0)
    temp, bias = _fit_platt(val_p, y_val)
    test_cal = _sigmoid((test_p + bias) / temp)

    out: dict[str, Any] = {
        "name": name,
        "fit_roc_auc": round(float(roc_auc_score(y_test[test_bin], test_p[test_bin])), 4),
        "fit_pr_auc": round(float(average_precision_score(y_test[test_bin], test_p[test_bin])), 4),
        "ece": _ece(test_cal, y_test),
        "ordinal_spearman_rho": round(float(spearmanr(test_p, y_test).statistic), 4),
        "ordinal_kendall_tau": round(float(kendalltau(test_p, y_test).statistic), 4),
        "val_roc_auc": round(float(roc_auc_score(y_val[val_bin], val_p[val_bin])), 4),
        "val_ordinal_spearman_rho": round(float(spearmanr(val_p, y_val).statistic), 4),
        "platt_temp": round(temp, 4),
        "platt_bias": round(bias, 4),
    }
    if netsol_p is not None and y_netsol is not None and len(netsol_p) == len(y_netsol):
        out["netsol_spearman_rho"] = round(float(spearmanr(netsol_p, y_netsol).statistic), 4)
    return out


def _score_v4_models_if_needed(splits: dict[str, Any], out_cache: Path) -> dict[str, dict[str, np.ndarray]]:
    """Cache raw val/test/netsol scores for v4.0 Bi-v2 and CE-v1 locally once."""
    if out_cache.exists():
        d = np.load(out_cache, allow_pickle=False)
        return {
            "bge_small_v2": {"val": d["bi_val"], "test": d["bi_test"], "netsol": d["bi_netsol"], "train": d["bi_train"]},
            "reranker_v1": {"val": d["ce_val"], "test": d["ce_test"], "netsol": d["ce_netsol"], "train": d["ce_train"]},
        }

    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_fit, val_fit, test_3class, netsol_val = splits["train_fit"], splits["val_fit"], splits["test_3class"], splits["netsol_val"]

    bi_path = _SCRIPT_DIR / "kaggle_v4_output" / "resumeiq-bge-small-v2"
    bi_name = str(bi_path) if bi_path.exists() else "ash-myth/resumeiq-bge-small-v2"
    v4._log_step(f"Caching v4.0 Bi-v2 predictions from {bi_name}...")
    bi = SentenceTransformer(bi_name, device=device)
    bi.max_seq_length = 384

    def _bi_cos(rows: list, bi_model=bi) -> np.ndarray:
        qs = [f"{v4.BGE_QUERY_PREFIX}{r.jd_bi}" for r in rows]
        ds = [r.res_bi for r in rows]
        qv = v4._encode_unique_bi(bi_model, qs, batch_size=64)
        dv = v4._encode_unique_bi(bi_model, ds, batch_size=64)
        return np.sum(qv * dv, axis=1).astype(np.float32)

    bi_train, bi_val, bi_test, bi_netsol = _bi_cos(train_fit), _bi_cos(val_fit), _bi_cos(test_3class), _bi_cos(netsol_val)
    del bi
    v4._clear_cuda()

    ce_path = _SCRIPT_DIR / "kaggle_v4_output" / "resumeiq-reranker-v1"
    ce_name = str(ce_path) if ce_path.exists() else "ash-myth/resumeiq-reranker-v1"
    v4._log_step(f"Caching v4.0 CE-v1 predictions from {ce_name}...")
    tok = AutoTokenizer.from_pretrained(ce_name)
    mod = AutoModelForSequenceClassification.from_pretrained(ce_name).to(device)
    ce_train = np.asarray(v4._predict_ce_logits(mod, tok, [(r.jd_ce, r.res_ce) for r in train_fit], device, 512, 32), dtype=np.float32)
    ce_val = np.asarray(v4._predict_ce_logits(mod, tok, [(r.jd_ce, r.res_ce) for r in val_fit], device, 512, 32), dtype=np.float32)
    ce_test = np.asarray(v4._predict_ce_logits(mod, tok, [(r.jd_ce, r.res_ce) for r in test_3class], device, 512, 32), dtype=np.float32)
    ce_netsol = np.asarray(v4._predict_ce_logits(mod, tok, [(r.jd_ce, r.res_ce) for r in netsol_val], device, 512, 32), dtype=np.float32)
    del mod, tok
    v4._clear_cuda()

    out_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_cache, bi_train=bi_train, bi_val=bi_val, bi_test=bi_test, bi_netsol=bi_netsol, ce_train=ce_train, ce_val=ce_val, ce_test=ce_test, ce_netsol=ce_netsol)
    return {
        "bge_small_v2": {"val": bi_val, "test": bi_test, "netsol": bi_netsol, "train": bi_train},
        "reranker_v1": {"val": ce_val, "test": ce_test, "netsol": ce_netsol, "train": ce_train},
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="ResumeIQ v4.1 multi-family ensemble & multi-modal stacker.")
    parser.add_argument("--deberta-preds", type=Path, default=_SCRIPT_DIR / "kaggle_v4_1_deberta_out" / "deberta_preds.npz")
    parser.add_argument("--qwen-preds", type=Path, default=_SCRIPT_DIR / "kaggle_v4_1_qwen_out" / "qwen_preds.npz")
    parser.add_argument("--m3-preds", type=Path, default=_SCRIPT_DIR / "kaggle_v4_1_m3_out" / "m3_preds.npz")
    parser.add_argument("--multichunk", type=Path, default=_SCRIPT_DIR.parent / "data" / "cache" / "multichunk_preds.npz")
    parser.add_argument("--tabular", type=Path, default=_SCRIPT_DIR.parent / "data" / "v4_1_tabular_features.npz")
    parser.add_argument("--out-json", type=Path, default=_SCRIPT_DIR.parent / "data" / "eval_v4_1_metrics.json")
    parser.add_argument("--teacher-out", type=Path, default=_SCRIPT_DIR.parent / "data" / "super_teacher_probs.npz")
    args = parser.parse_args()

    splits = v4.build_splits(seed=42)
    y_train = np.array([r.label for r in splits["train_fit"]], dtype=np.float32)
    y_val = np.array([r.label for r in splits["val_fit"]], dtype=np.float32)
    y_test = np.array([r.label for r in splits["test_3class"]], dtype=np.float32)
    y_netsol = np.array([r.label for r in splits["netsol_val"]], dtype=np.float32)
    val_groups = np.array([r.jd_hash for r in splits["val_fit"]])

    v4_cache = _SCRIPT_DIR.parent / "data" / "cache" / "v4_0_preds_cache.npz"
    preds = _score_v4_models_if_needed(splits, v4_cache)

    for label, path in [("deberta_v3_large", args.deberta_preds), ("qwen2_5_3b_qlora", args.qwen_preds), ("bge_reranker_v2_m3", args.m3_preds)]:
        if path.exists():
            d = np.load(path, allow_pickle=False)
            preds[label] = {
                "val": d["val_logits"].astype(np.float32),
                "test": d["test_logits"].astype(np.float32),
                "netsol": d["netsol_logits"].astype(np.float32),
                "train": d["train_logits"].astype(np.float32) if "train_logits" in d else None,
            }
            v4._log_step(f"Loaded {label} from {path}")

    if args.multichunk.exists():
        mc = np.load(args.multichunk, allow_pickle=False)
        if "bi_val_max" in mc and "bi_test_max" in mc and "bi_net_max" in mc:
            preds["bge_small_v2_chunk_max"] = {
                "val": mc["bi_val_max"].astype(np.float32),
                "test": mc["bi_test_max"].astype(np.float32),
                "netsol": mc["bi_net_max"].astype(np.float32),
                "train": None,
            }
            v4._log_step(f"Loaded bge_small_v2_chunk_max from {args.multichunk}")

    names = list(preds.keys())
    v4._log_step(f"Ensembling {len(names)} model families: {names}")

    # Calibrate each model strictly on val_fit so all probabilities share [0, 1] scale!
    cal_val, cal_test, cal_netsol, cal_train = {}, {}, {}, {}
    individual_eval = {}
    for m in names:
        temp, bias = _fit_platt(preds[m]["val"], y_val)
        cal_val[m] = _sigmoid((preds[m]["val"] + bias) / temp)
        cal_test[m] = _sigmoid((preds[m]["test"] + bias) / temp)
        cal_netsol[m] = _sigmoid((preds[m]["netsol"] + bias) / temp)
        if preds[m].get("train") is not None:
            cal_train[m] = _sigmoid((preds[m]["train"] + bias) / temp)
        individual_eval[m] = _eval_array(m, preds[m]["val"], preds[m]["test"], y_val, y_test, preds[m]["netsol"], y_netsol)

    # Optimize simplex weights on val_fit via random Dirichlet search maximizing ROC-AUC + 0.35 * Spearman
    rng = np.random.default_rng(42)
    mat_val = np.column_stack([cal_val[m] for m in names])
    mat_test = np.column_stack([cal_test[m] for m in names])
    mat_netsol = np.column_stack([cal_netsol[m] for m in names])

    val_bin = (y_val == 0.0) | (y_val == 1.0)
    best_w = np.ones(len(names)) / len(names)
    best_obj = -1e9
    for _ in range(4000):
        w = rng.dirichlet(np.ones(len(names)))
        s = mat_val @ w
        obj = float(roc_auc_score(y_val[val_bin], s[val_bin])) + 0.35 * float(spearmanr(s, y_val).statistic)
        if obj > best_obj:
            best_obj = obj
            best_w = w

    ens_val = mat_val @ best_w
    ens_test = mat_test @ best_w
    ens_netsol = mat_netsol @ best_w
    ens_results: dict[str, Any] = {
        "neural_simplex_blend": _eval_array("neural_simplex_blend", ens_val, ens_test, y_val, y_test, ens_netsol, y_netsol),
        "weights": {m: round(float(w), 4) for m, w in zip(names, best_w, strict=True)},
    }

    # Rank-average blend (zero calibration sensitivity!)
    rank_val = np.column_stack([rankdata(preds[m]["val"]) / len(y_val) for m in names]) @ best_w
    rank_test = np.column_stack([rankdata(preds[m]["test"]) / len(y_test) for m in names]) @ best_w
    rank_netsol = np.column_stack([rankdata(preds[m]["netsol"]) / len(y_netsol) for m in names]) @ best_w
    ens_results["neural_rank_avg"] = _eval_array("neural_rank_avg", rank_val, rank_test, y_val, y_test, rank_netsol, y_netsol)

    # Train-fitted single tabular scalar (fit on ALL 5,421 train_fit rows, NOT tiny 813-row val_fit!)
    if args.tabular.exists():
        tab = np.load(args.tabular, allow_pickle=False)
        try:
            import lightgbm as lgb

            tab_lgb = lgb.LGBMRegressor(
                n_estimators=250,
                learning_rate=0.03,
                num_leaves=15,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
            )
            tab_lgb.fit(tab["train_X"], tab["train_y"])
            tab_val = tab_lgb.predict(tab["val_X"]).astype(np.float32)
            tab_test = tab_lgb.predict(tab["test_X"]).astype(np.float32)
            tab_netsol = tab_lgb.predict(tab["netsol_X"]).astype(np.float32)
            individual_eval["tabular_lgb_5421"] = _eval_array(
                "tabular_lgb_5421", tab_val, tab_test, y_val, y_test, tab_netsol, y_netsol
            )

            # Blend 1 clean tabular scalar with the neural rank-average
            r_tab_v = rankdata(tab_val) / len(y_val)
            r_tab_t = rankdata(tab_test) / len(y_test)
            r_tab_n = rankdata(tab_netsol) / len(y_netsol)
            best_wt = 0.0
            best_obj_t = -1e9
            for wt in (0.0, 0.04, 0.06, 0.08, 0.10, 0.12):
                cand_v = (1.0 - wt) * rank_val + wt * r_tab_v
                obj_t = float(roc_auc_score(y_val[val_bin], cand_v[val_bin])) + 0.35 * float(spearmanr(cand_v, y_val).statistic)
                if obj_t > best_obj_t:
                    best_obj_t = obj_t
                    best_wt = wt
            mm_v = (1.0 - best_wt) * rank_val + best_wt * r_tab_v
            mm_t = (1.0 - best_wt) * rank_test + best_wt * r_tab_t
            mm_n = (1.0 - best_wt) * rank_netsol + best_wt * r_tab_n
            ens_results["multimodal_rank_blend"] = _eval_array(
                "multimodal_rank_blend", mm_v, mm_t, y_val, y_test, mm_n, y_netsol
            )
            ens_results["multimodal_tab_weight"] = best_wt
        except Exception as exc:
            v4._log_step(f"Tabular LGB scalar skipped: {exc}")

        # Compact neural + 1-scalar Ridge/Logistic check (prevents 19-feature overfitting on 813 rows!)
        X_val_full = np.column_stack([mat_val, tab_val]) if "tab_val" in locals() else mat_val
        X_test_full = np.column_stack([mat_test, tab_test]) if "tab_test" in locals() else mat_test
        X_netsol_full = np.column_stack([mat_netsol, tab_netsol]) if "tab_netsol" in locals() else mat_netsol

        scaler = StandardScaler()
        X_val_s = scaler.fit_transform(X_val_full)
        X_test_s = scaler.transform(X_test_full)
        X_netsol_s = scaler.transform(X_netsol_full)

        gkf = GroupKFold(n_splits=5)
        oof_ridge = np.zeros_like(y_val)
        oof_log = np.zeros_like(y_val)
        for tr_idx, va_idx in gkf.split(X_val_s, y_val, groups=val_groups):
            rg = Ridge(alpha=50.0).fit(X_val_s[tr_idx], y_val[tr_idx])
            oof_ridge[va_idx] = rg.predict(X_val_s[va_idx])
            mask_tr = (y_val[tr_idx] == 0.0) | (y_val[tr_idx] == 1.0)
            lr = LogisticRegression(C=0.1, max_iter=1000).fit(X_val_s[tr_idx][mask_tr], y_val[tr_idx][mask_tr])
            oof_log[va_idx] = lr.predict_proba(X_val_s[va_idx])[:, 1]

        rg_full = Ridge(alpha=50.0).fit(X_val_s, y_val)
        lr_mask = (y_val == 0.0) | (y_val == 1.0)
        lr_full = LogisticRegression(C=0.1, max_iter=1000).fit(X_val_s[lr_mask], y_val[lr_mask])

        ens_results["multimodal_ridge_compact"] = _eval_array("multimodal_ridge_compact", oof_ridge, rg_full.predict(X_test_s), y_val, y_test, rg_full.predict(X_netsol_s), y_netsol)
        ens_results["multimodal_logistic_compact"] = _eval_array("multimodal_logistic_compact", oof_log, lr_full.predict_proba(X_test_s)[:, 1], y_val, y_test, lr_full.predict_proba(X_netsol_s)[:, 1], y_netsol)

    # Build super-teacher soft probs on train_fit for Phase 6 MiniLM distillation
    avail_train = [m for m in names if m in cal_train]
    if avail_train:
        tw = np.array([best_w[names.index(m)] for m in avail_train], dtype=np.float64)
        tw /= tw.sum()
        super_train_prob = np.column_stack([cal_train[m] for m in avail_train]) @ tw
        super_train_blend = (0.4 * y_train + 0.6 * super_train_prob).astype(np.float32)
        np.savez_compressed(
            args.teacher_out,
            models_used=np.array(avail_train),
            weights=tw.astype(np.float32),
            train_teacher_prob=super_train_prob.astype(np.float32),
            train_blended_target=super_train_blend,
            val_teacher_prob=ens_val.astype(np.float32),
        )
        v4._log_step(f"Saved super-teacher soft targets -> {args.teacher_out} (models={avail_train})")

    report = {
        "pipeline_version": "4.1",
        "models_loaded": names,
        "individual_models": individual_eval,
        "ensembles": ens_results,
    }
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
