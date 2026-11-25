"""Upload locally downloaded Kaggle Bi-Encoder artifacts to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi


def build_model_card(metrics: dict, repo_id: str) -> str:
    base = metrics.get("baseline", {})
    ft = metrics.get("fine_tuned", {})
    return f"""---
library_name: sentence-transformers
pipeline_tag: sentence-similarity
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
    parser = argparse.ArgumentParser(description="Publish Kaggle-trained Bi-Encoder to Hugging Face Hub.")
    parser.add_argument("--model-dir", type=Path, default=Path("training/kaggle_output/resumeiq-bge-small-v1"))
    parser.add_argument("--metrics-json", type=Path, default=Path("training/kaggle_output/eval_metrics.json"))
    parser.add_argument("--repo-id", default="ash-myth/resumeiq-bge-small-v1")
    args = parser.parse_args()

    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set in environment or .env")
    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8")) if args.metrics_json.exists() else {}
    (args.model_dir / "README.md").write_text(build_model_card(metrics, args.repo_id), encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(args.model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload contrastively fine-tuned ResumeIQ Bi-Encoder with multi-domain eval metrics",
    )
    print(f"Published {args.repo_id} successfully.")


if __name__ == "__main__":
    main()
