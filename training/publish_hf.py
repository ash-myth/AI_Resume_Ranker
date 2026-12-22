"""Upload locally downloaded Kaggle Bi-Encoder or Cross-Encoder artifacts to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import HfApi


def _infer_v4_pair(metrics: dict[str, Any], repo_id: str, kind: str, model_key: str | None) -> tuple[str, dict, str, dict]:
    models = metrics.get("models", {})
    low = repo_id.lower()
    if model_key and model_key in models:
        ft_key = model_key
    elif kind == "cross-encoder":
        ft_key = "resumeiq_minilm_reranker_v1" if "minilm" in low else "resumeiq_reranker_v1"
    else:
        ft_key = "resumeiq_bge_small_v2" if "v2" in low else "resumeiq_bge_small_v1"

    if ft_key == "resumeiq_minilm_reranker_v1":
        base_key = "minilm_reranker_base"
    elif ft_key == "resumeiq_reranker_v1":
        base_key = "bge_reranker_base"
    else:
        base_key = "bge_small_base"

    return base_key, models.get(base_key, {}), ft_key, models.get(ft_key, {})


def _build_v4_card(metrics: dict[str, Any], repo_id: str, kind: str, model_key: str | None) -> str:
    base_key, base, ft_key, ft = _infer_v4_pair(metrics, repo_id, kind, model_key)
    cfg = metrics.get("config", {})
    ds_stats = metrics.get("dataset_stats", {})
    counts = ds_stats.get("counts", {})
    hn = metrics.get("hard_negative_mining", {})
    calib = (metrics.get("calibration") or {}).get(repo_id.split("/")[-1], {})

    if kind == "cross-encoder":
        pipeline_tag = "text-ranking"
        base_model = cfg.get("minilm_base" if "minilm" in ft_key else "ce_base", "BAAI/bge-reranker-base")
        usage = f"""```python
from sentence_transformers import CrossEncoder
import torch

model = CrossEncoder("{repo_id}", activation_fn=torch.nn.Identity(), max_length=512)
logits = model.predict([("Senior Python ML Engineer...", "Experience: Led PyTorch LLM serving...")])
```"""
        tags = """- sentence-transformers
- cross-encoder
- reranker
- knowledge-distillation
- resume-ranking
- resumeiq"""
        role_desc = (
            f"Distilled CPU Cross-Encoder student (`{base_model}`)"
            if "minilm" in ft_key
            else f"Calibrated Cross-Encoder teacher (`{base_model}`)"
        )
    else:
        pipeline_tag = "sentence-similarity"
        base_model = cfg.get("bi_base", "BAAI/bge-small-en-v1.5")
        usage = f"""```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{repo_id}")
```"""
        tags = """- sentence-transformers
- contrastive-learning
- knowledge-distillation
- resume-ranking
- information-retrieval
- resumeiq"""
        role_desc = (
            f"Two-pass curriculum Bi-Encoder (`{base_model}`) trained with MNRL + hard negatives "
            "and distilled via CoSENT + MarginMSE from `resumeiq-reranker-v1`"
        )

    temp = calib.get("temperature", ft.get("calibration_temperature", "N/A"))
    bias = calib.get("bias", ft.get("calibration_bias", "N/A"))

    return f"""---
library_name: sentence-transformers
pipeline_tag: {pipeline_tag}
base_model: {base_model}
tags:
{tags}
license: apache-2.0
---

# {repo_id}

{role_desc} for **ResumeIQ v4.0**. Trained on leak-free, SHA-256 deduplicated splits across `cnamuangtoun/resume-job-description-fit` (all 3 classes: Good / Potential / No Fit) and `netsol/resume-score-details` (continuous scores).

## Training & Data Summary
- **Pipeline Version:** `{metrics.get("pipeline_version", "4.0")}`
- **Base Model:** `{base_model}`
- **Train / Val / Test (3-class) / Netsol Val:** {counts.get("train_fit", "N/A")} / {counts.get("val_fit", "N/A")} / {counts.get("test_3class", "N/A")} / {counts.get("netsol_val", "N/A")}
- **Leaked Test Duplicates Removed:** {ds_stats.get("leaked_removed_fit", 0)} (fit) + {ds_stats.get("leaked_removed_netsol", 0)} (netsol)
- **Mined Hard Triplets:** {hn.get("total_triplets", "N/A")} ({hn.get("breakdown", {})})
- **Calibration (Platt on held-out val):** `temperature={temp}`, `bias={bias}`

## Held-Out 4-Suite Evaluation (`{base_key}` vs `{ft_key}`)

| Suite / Metric | Base (`{base_key}`) | Fine-Tuned (`{ft_key}`) |
| --- | ---: | ---: |
| Binary Fit ROC-AUC | {base.get("fit_roc_auc", "N/A")} | **{ft.get("fit_roc_auc", "N/A")}** |
| Binary Fit PR-AUC | {base.get("fit_pr_auc", "N/A")} | **{ft.get("fit_pr_auc", "N/A")}** |
| Good vs No-Fit Margin | {base.get("good_vs_nofit_margin", "N/A")} | **{ft.get("good_vs_nofit_margin", "N/A")}** |
| Calibrated ECE (10-bin) | {base.get("ece", "N/A")} | **{ft.get("ece", "N/A")}** |
| 3-Class Ordinal Spearman rho | {base.get("ordinal_spearman_rho", "N/A")} | **{ft.get("ordinal_spearman_rho", "N/A")}** |
| 3-Class Ordinal Kendall tau | {base.get("ordinal_kendall_tau", "N/A")} | **{ft.get("ordinal_kendall_tau", "N/A")}** |
| Pairwise Accuracy (G>P / P>N / G>N) | {base.get("pairwise_acc", "N/A")} | **{ft.get("pairwise_acc", "N/A")}** |
| Netsol Spearman rho | {base.get("netsol_spearman_rho", "N/A")} | **{ft.get("netsol_spearman_rho", "N/A")}** |
| Netsol Pearson r | {base.get("netsol_pearson_r", "N/A")} | **{ft.get("netsol_pearson_r", "N/A")}** |
| Netsol MAE | {base.get("netsol_mae", "N/A")} | **{ft.get("netsol_mae", "N/A")}** |
| Hard 1v15 BM25 NDCG@5 | {base.get("hard_ndcg_at_5", "N/A")} | **{ft.get("hard_ndcg_at_5", "N/A")}** |
| Hard 1v15 BM25 NDCG@10 | {base.get("hard_ndcg_at_10", "N/A")} | **{ft.get("hard_ndcg_at_10", "N/A")}** |
| Hard 1v15 BM25 MRR | {base.get("hard_mrr", "N/A")} | **{ft.get("hard_mrr", "N/A")}** |
| Hard 1v15 BM25 Recall@3 | {base.get("hard_recall_at_3", "N/A")} | **{ft.get("hard_recall_at_3", "N/A")}** |
| v3-Compat 1v7 Random NDCG@5 | {base.get("ranking_ndcg_at_5", "N/A")} | **{ft.get("ranking_ndcg_at_5", "N/A")}** |
| v3-Compat 1v7 Random MRR | {base.get("ranking_mrr", "N/A")} | **{ft.get("ranking_mrr", "N/A")}** |
| Composite Score | {base.get("composite_score", "N/A")} | **{ft.get("composite_score", "N/A")}** |

## Usage

{usage}
"""


def build_model_card(
    metrics: dict[str, Any],
    repo_id: str,
    kind: str = "bi-encoder",
    model_key: str | None = None,
) -> str:
    if metrics.get("pipeline_version") == "4.0" or "models" in metrics:
        return _build_v4_card(metrics, repo_id, kind=kind, model_key=model_key)

    base = metrics.get("baseline", {})
    ft = metrics.get("fine_tuned", {})
    pipeline_tag = "text-ranking" if kind == "cross-encoder" else "sentence-similarity"
    return f"""---
library_name: sentence-transformers
pipeline_tag: {pipeline_tag}
base_model: {metrics.get("base_model", "BAAI/bge-small-en-v1.5")}
tags:
- sentence-transformers
- contrastive-learning
- resume-ranking
- information-retrieval
- resumeiq
license: apache-2.0
---

# {repo_id}

Contrastively fine-tuned `BAAI/bge-small-en-v1.5` bi-encoder trained across multi-domain Resume-JD datasets (`cnamuangtoun/resume-job-description-fit` / `facehuggerapoorv/resume-jd-match` and `netsol/resume-score-details`) with `MultipleNegativesRankingLoss` and hard negatives for **ResumeIQ**.

## Training Configuration
- **Base Model:** `{metrics.get("base_model", "BAAI/bge-small-en-v1.5")}`
- **Contrastive Triplets:** {metrics.get("train_triplets", "N/A")}
- **Epochs:** {metrics.get("epochs", 3)} | **Batch Size:** {metrics.get("batch_size", 64)} | **LR:** {metrics.get("learning_rate", 2e-5)}

## Held-Out Multi-Domain Evaluation (Before vs After Fine-Tuning)

| Metric | Base `bge-small-en-v1.5` | Fine-Tuned `resumeiq-bge-small-v1` |
| --- | ---: | ---: |
| Binary Fit ROC-AUC | {base.get("fit_roc_auc", "N/A")} | **{ft.get("fit_roc_auc", "N/A")}** |
| Binary Fit PR-AUC | {base.get("fit_pr_auc", "N/A")} | **{ft.get("fit_pr_auc", "N/A")}** |
| Good vs No-Fit Cosine Margin | {base.get("good_vs_nofit_margin", "N/A")} | **{ft.get("good_vs_nofit_margin", "N/A")}** |
| Cross-Domain Ranking NDCG@5 | {base.get("ranking_ndcg_at_5", "N/A")} | **{ft.get("ranking_ndcg_at_5", "N/A")}** |
| Cross-Domain Ranking MRR | {base.get("ranking_mrr", "N/A")} | **{ft.get("ranking_mrr", "N/A")}** |
| Continuous Score Spearman rho | {base.get("netsol_spearman_rho", "N/A")} | **{ft.get("netsol_spearman_rho", "N/A")}** |

## Usage

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{repo_id}")
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish Kaggle-trained Bi-Encoder or Cross-Encoder to Hugging Face Hub.")
    parser.add_argument("--model-dir", type=Path, default=Path("training/kaggle_output/resumeiq-bge-small-v1"))
    parser.add_argument("--metrics-json", type=Path, default=Path("training/kaggle_output/eval_metrics.json"))
    parser.add_argument("--repo-id", default="ash-myth/resumeiq-bge-small-v1")
    parser.add_argument("--kind", choices=["bi-encoder", "cross-encoder"], default="bi-encoder")
    parser.add_argument("--model-key", default=None, help="Optional key in eval_v4_metrics.json['models'].")
    args = parser.parse_args()

    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set in environment or .env")
    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8")) if args.metrics_json.exists() else {}
    (args.model_dir / "README.md").write_text(
        build_model_card(metrics, args.repo_id, kind=args.kind, model_key=args.model_key),
        encoding="utf-8",
    )

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    commit_label = "Cross-Encoder" if args.kind == "cross-encoder" else "Bi-Encoder"
    api.upload_folder(
        folder_path=str(args.model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"Upload ResumeIQ {commit_label} ({args.repo_id}) with multi-domain eval metrics",
    )
    print(f"Published {args.repo_id} ({args.kind}) successfully.")


if __name__ == "__main__":
    main()
