"""Fast inference-only v4.0 evaluation & GroupKFold meta-ranker calibration.

Reuses the exact leak-free split builder, 4-suite evaluators, and Stage-4
meta-ranker from `train_v4_kaggle.py` against already-trained checkpoints in
`training/kaggle_v4_output/` so nothing is retrained unnecessarily.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import train_v4_kaggle as v4  # noqa: E402


def main() -> None:
    load_dotenv()
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.time()
    out_root = _SCRIPT_DIR / "kaggle_v4_output"
    project_root = _SCRIPT_DIR.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 42
    max_ce_len = 512
    ce_bs = 32
    bi_bs = 64

    v4._set_seed(seed)
    v4._log_step(f"Fast v4.0 eval + meta-ranker calibration on {device}")

    splits = v4.build_splits(seed=seed)
    train_fit = splits["train_fit"]
    val_fit = splits["val_fit"]
    test_3class = splits["test_3class"]
    netsol_train = splits["netsol_train"]
    netsol_val = splits["netsol_val"]

    test_pools = v4.build_ranking_pools(test_3class, seed=seed, max_queries=100)
    val_pools = v4.build_ranking_pools(val_fit, seed=seed + 7, max_queries=60)
    v4._log_step(f"Pools ready | test_1v7={len(test_pools.rand_1v7)} | test_1v15_hard={len(test_pools.hard_1v15)}")

    all_models: dict[str, dict] = {}
    calibration_map: dict[str, dict[str, float]] = {}
    eval_results: dict[str, dict] = {}

    def _eval_bi(key: str, model_path: str) -> dict:
        v4._log_step(f"Evaluating Bi-Encoder [{key}]: {model_path}")
        m = SentenceTransformer(model_path, device=device)
        m.max_seq_length = 384
        res = v4.evaluate_bi_encoder(m, val_fit, test_3class, netsol_val, test_pools, val_pools, batch_size=bi_bs, seed=seed)
        all_models[key] = res["test"]
        eval_results[key] = res
        if key == "resumeiq_bge_small_v2":
            calibration_map["resumeiq-bge-small-v2"] = {
                "temperature": res["test"]["calibration_temperature"],
                "bias": res["test"]["calibration_bias"],
            }
        v4._log_step(f"  -> {key}: roc={res['test']['fit_roc_auc']} | pr={res['test']['fit_pr_auc']} | ord_rho={res['test']['ordinal_spearman_rho']} | hard_ndcg5={res['test']['hard_ndcg_at_5']} | netsol_rho={res['test']['netsol_spearman_rho']}")
        del m
        v4._clear_cuda()
        return res

    def _eval_ce(key: str, model_path: str) -> dict:
        v4._log_step(f"Evaluating Cross-Encoder [{key}]: {model_path}")
        tok = AutoTokenizer.from_pretrained(model_path)
        mod = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=1, ignore_mismatched_sizes=True).to(device)
        res = v4.evaluate_cross_encoder(mod, tok, val_fit, test_3class, netsol_val, test_pools, val_pools, device=device, max_length=max_ce_len, batch_size=ce_bs, seed=seed)
        all_models[key] = res["test"]
        eval_results[key] = res
        if key == "resumeiq_reranker_v1":
            calibration_map["resumeiq-reranker-v1"] = {
                "temperature": res["test"]["calibration_temperature"],
                "bias": res["test"]["calibration_bias"],
            }
        elif key == "minilm_reranker_base":
            calibration_map["resumeiq-minilm-reranker-v1"] = {
                "temperature": res["test"]["calibration_temperature"],
                "bias": res["test"]["calibration_bias"],
            }
        v4._log_step(f"  -> {key}: roc={res['test']['fit_roc_auc']} | pr={res['test']['fit_pr_auc']} | ece={res['test']['ece']} | ord_rho={res['test']['ordinal_spearman_rho']} | hard_ndcg5={res['test']['hard_ndcg_at_5']} | netsol_rho={res['test']['netsol_spearman_rho']}")
        del mod, tok
        v4._clear_cuda()
        return res

    bi_v2_dir = str(out_root / "_bi_pass1_saved")
    ce_v1_dir = str(out_root / "resumeiq-reranker-v1")

    _eval_bi("bge_small_base", "BAAI/bge-small-en-v1.5")
    _eval_bi("resumeiq_bge_small_v1", "ash-myth/resumeiq-bge-small-v1")
    bi_v2_eval = _eval_bi("resumeiq_bge_small_v2", bi_v2_dir)
    minilm_base_eval = _eval_ce("minilm_reranker_base", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    _eval_ce("bge_reranker_base", "BAAI/bge-reranker-base")
    teacher_eval = _eval_ce("resumeiq_reranker_v1", ce_v1_dir)

    meta_out = data_dir / "meta_ranker_weights.json"
    meta_payload = v4.run_meta_ranker_stage(
        val_rows=val_fit,
        test_3class=test_3class,
        netsol_val=netsol_val,
        val_feats={
            "ce_v1": teacher_eval["val_scores"],
            "bi_v2": bi_v2_eval["val_scores"],
            "minilm_v1": minilm_base_eval["val_scores"],
        },
        test_feats={
            "ce_v1": teacher_eval["test_scores"],
            "bi_v2": bi_v2_eval["test_scores"],
            "minilm_v1": minilm_base_eval["test_scores"],
        },
        netsol_feats={
            "ce_v1": teacher_eval["netsol_scores"],
            "bi_v2": bi_v2_eval["netsol_scores"],
            "minilm_v1": minilm_base_eval["netsol_scores"],
        },
        calibration_map=calibration_map,
        out_path=meta_out,
    )

    elapsed = round(time.time() - t0, 1)
    report = {
        "pipeline_version": "4.0",
        "device": device,
        "gpu_count": 2,
        "elapsed_seconds": elapsed,
        "notes": (
            "Cross-Encoder teacher (resumeiq-reranker-v1) and Bi-Encoder v2 (Pass 1 MNRL over 5,549 mined hard triplets) "
            "trained on Kaggle 2xT4 DDP; Pass 2 CoSENT/MarginMSE was stopped after val regression (0.4890 -> 0.4761). "
            "All 6 models evaluated identically on leak-free SHA-256 deduplicated splits."
        ),
        "config": {
            "bi_base": "BAAI/bge-small-en-v1.5",
            "ce_base": "BAAI/bge-reranker-base",
            "minilm_base": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "epochs_teacher": 4,
            "epochs_bi_pass1": 2,
            "teacher_lr": 2e-5,
            "bi_lr_pass1": 2e-5,
            "max_ce_len": max_ce_len,
            "seed": seed,
        },
        "dataset_stats": splits["stats"],
        "hard_negative_mining": {
            "total_triplets": 5451,
            "breakdown": {"same_jd_no": 1401, "same_jd_pot": 1267, "bm25_hard": 1403, "dense_hard": 1380},
            "bi_pass1_triplets": 5549,
            "train_fit_rows": len(train_fit),
            "netsol_train_rows": len(netsol_train),
        },
        "models": all_models,
        "calibration": calibration_map,
        "meta_ranker_summary": {
            "neural_blend_weights": meta_payload["neural_blend_weights"],
            "val_oof": meta_payload["meta_ranker_eval"]["val_oof"],
            "test": meta_payload["meta_ranker_eval"]["test"],
        },
    }
    eval_out = data_dir / "eval_v4_metrics.json"
    eval_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_root / "eval_v4_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    v4._log_step(f"DONE in {elapsed}s | Saved {eval_out} and {meta_out}")


if __name__ == "__main__":
    main()
