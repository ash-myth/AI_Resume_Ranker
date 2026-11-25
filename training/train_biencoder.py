"""Contrastive fine-tuning of BAAI/bge-small-en-v1.5 across multi-domain Resume-JD datasets."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _ensure_dependencies() -> None:
    try:
        import datasets  # noqa: F401
        import sentence_transformers

        major = int(sentence_transformers.__version__.split(".")[0])
        if major < 3:
            raise ImportError("Need sentence-transformers>=3")
    except Exception:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "sentence-transformers>=3.3.0",
                "datasets>=2.18.0",
                "accelerate>=0.30.0",
            ]
        )


def _clean_text(text: str, max_chars: int = 1600) -> str:
    return re.sub(r"\s+", " ", text or "").strip()[:max_chars]


def _load_fit_dataset():
    from datasets import load_dataset

    try:
        return load_dataset("cnamuangtoun/resume-job-description-fit"), "structured"
    except Exception:
        return load_dataset("facehuggerapoorv/resume-jd-match"), "tagged"


def _parse_fit_row(row: dict, mode: str) -> tuple[str, str, str] | None:
    label = str(row.get("label", "")).strip()
    if mode == "structured":
        jd = str(row.get("job_description_text", "")).strip()
        res = str(row.get("resume_text", "")).strip()
        return (jd, res, label) if jd and res else None

    segments = re.findall(r"<<(.*?)>>", str(row.get("text", "")), flags=re.S)
    if len(segments) >= 2:
        return segments[0].strip(), segments[1].strip(), label
    return None


def _load_netsol_records(seed: int = 42) -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]]]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files("netsol/resume-score-details", repo_type="dataset") if f.endswith(".json")
    )
    records: list[tuple[str, str, float]] = []
    for fname in files:
        try:
            local_p = hf_hub_download("netsol/resume-score-details", fname, repo_type="dataset")
            obj = json.loads(Path(local_p).read_text(encoding="utf-8"))
            inp = obj.get("input", {})
            out = obj.get("output", {})
            jd = str(inp.get("job_description", "")).strip()
            res = str(inp.get("resume", "")).strip()
            agg = (out.get("scores") or {}).get("aggregated_scores") or {}
            macro = float(agg.get("macro_scores", 0.0))
            micro = float(agg.get("micro_scores", 0.0))
            score_norm = max(0.0, min(1.0, ((macro + micro) / 2.0) / 10.0))
            if len(jd) > 80 and len(res) > 80:
                records.append((jd, res, score_norm))
        except Exception:
            continue

    rng = random.Random(seed)
    rng.shuffle(records)
    split_idx = int(len(records) * 0.85)
    return records[:split_idx], records[split_idx:]


def _extract_clauses(text: str, min_len: int = 25, max_len: int = 260) -> list[str]:
    clauses = []
    for ln in re.split(r"[\n\r]+|(?<=[.!?])\s+", text):
        c = re.sub(r"\s+", " ", ln).strip("-*• ")
        if min_len <= len(c) <= max_len:
            clauses.append(c)
    return clauses


def build_training_examples(seed: int = 42):
    from datasets import Dataset

    rng = random.Random(seed)
    ds_fit, mode = _load_fit_dataset()

    positives_by_jd: dict[str, list[str]] = {}
    negatives_by_jd: dict[str, list[str]] = {}
    raw_good_pairs: list[tuple[str, str]] = []
    all_resumes_pool: list[str] = []

    for row in ds_fit["train"]:
        parsed = _parse_fit_row(row, mode)
        if not parsed:
            continue
        jd, res, label = parsed
        jd_c, res_c = _clean_text(jd, 1400), _clean_text(res, 1600)
        all_resumes_pool.append(res_c)
        if label == "Good Fit":
            positives_by_jd.setdefault(jd_c, []).append(res_c)
            raw_good_pairs.append((jd, res))
        elif label == "No Fit":
            negatives_by_jd.setdefault(jd_c, []).append(res_c)

    netsol_train, netsol_val = _load_netsol_records(seed=seed)
    for jd, res, score_norm in netsol_train:
        jd_c, res_c = _clean_text(jd, 1400), _clean_text(res, 1600)
        all_resumes_pool.append(res_c)
        if score_norm >= 0.74:
            positives_by_jd.setdefault(jd_c, []).append(res_c)
            raw_good_pairs.append((jd, res))
        elif score_norm <= 0.55:
            negatives_by_jd.setdefault(jd_c, []).append(res_c)

    anchors: list[str] = []
    positives: list[str] = []
    negatives: list[str] = []

    # Document-level triplets with hard negatives from the same JD where available
    for jd_c, pos_list in positives_by_jd.items():
        hard_negs = negatives_by_jd.get(jd_c, [])
        for pos_c in pos_list:
            neg_c = rng.choice(hard_negs) if hard_negs else rng.choice(all_resumes_pool)
            anchors.append(f"{BGE_QUERY_PREFIX}{jd_c}")
            positives.append(pos_c)
            negatives.append(neg_c)

    # Requirement-clause to evidence-segment triplets matching ResumeIQ's late-interaction scoring
    for jd_raw, res_raw in raw_good_pairs:
        jd_clauses = _extract_clauses(jd_raw)
        res_clauses = _extract_clauses(res_raw)
        if jd_clauses and res_clauses:
            jd_sub = rng.choice(jd_clauses[:10])
            res_sub = " ".join(rng.sample(res_clauses, min(2, len(res_clauses))))
            neg_sub = rng.choice(all_resumes_pool)[:360]
            anchors.append(f"{BGE_QUERY_PREFIX}{jd_sub}")
            positives.append(res_sub)
            negatives.append(neg_sub)

    indices = list(range(len(anchors)))
    rng.shuffle(indices)
    train_ds = Dataset.from_dict(
        {
            "anchor": [anchors[i] for i in indices],
            "positive": [positives[i] for i in indices],
            "negative": [negatives[i] for i in indices],
        }
    )

    test_fit_rows: list[tuple[str, str, int]] = []
    for row in ds_fit["test"]:
        parsed = _parse_fit_row(row, mode)
        if not parsed:
            continue
        jd, res, label = parsed
        if label in ("Good Fit", "No Fit"):
            test_fit_rows.append((_clean_text(jd, 1400), _clean_text(res, 1600), 1 if label == "Good Fit" else 0))

    return train_ds, test_fit_rows, netsol_val


def evaluate_model(
    model,
    test_fit_rows: list[tuple[str, str, int]],
    netsol_val: list[tuple[str, str, float]],
    seed: int = 42,
) -> dict[str, float]:
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score

    jds = [f"{BGE_QUERY_PREFIX}{r[0]}" for r in test_fit_rows]
    ress = [r[1] for r in test_fit_rows]
    labels = np.asarray([r[2] for r in test_fit_rows], dtype=np.int32)

    q_vecs = model.encode(jds, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    d_vecs = model.encode(ress, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    sims = np.sum(q_vecs * d_vecs, axis=1)

    roc_auc = float(roc_auc_score(labels, sims))
    pr_auc = float(average_precision_score(labels, sims))
    pos_mean = float(sims[labels == 1].mean())
    neg_mean = float(sims[labels == 0].mean())

    rng = random.Random(seed)
    pos_indices = np.where(labels == 1)[0].tolist()
    neg_indices = np.where(labels == 0)[0].tolist()
    rng.shuffle(pos_indices)
    pool_queries = pos_indices[: min(100, len(pos_indices))]

    ndcgs: list[float] = []
    mrrs: list[float] = []
    for pos_idx in pool_queries:
        distractors = rng.sample(neg_indices, min(7, len(neg_indices)))
        cand_indices = [pos_idx] + distractors
        cand_vecs = d_vecs[cand_indices]
        cand_scores = np.dot(cand_vecs, q_vecs[pos_idx])
        order = np.argsort(-cand_scores)
        pos_rank = int(np.where(order == 0)[0][0]) + 1
        mrrs.append(1.0 / pos_rank)
        dcg = 1.0 / np.log2(pos_rank + 1) if pos_rank <= 5 else 0.0
        ndcgs.append(float(dcg))

    n_jds = [f"{BGE_QUERY_PREFIX}{_clean_text(x[0], 1400)}" for x in netsol_val]
    n_res = [_clean_text(x[1], 1600) for x in netsol_val]
    n_gold = np.asarray([x[2] for x in netsol_val], dtype=np.float32)

    nq = model.encode(n_jds, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    nr = model.encode(n_res, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    n_sims = np.sum(nq * nr, axis=1)
    rho = float(spearmanr(n_sims, n_gold).statistic)

    return {
        "fit_roc_auc": round(roc_auc, 4),
        "fit_pr_auc": round(pr_auc, 4),
        "good_vs_nofit_margin": round(pos_mean - neg_mean, 4),
        "ranking_ndcg_at_5": round(float(np.mean(ndcgs)), 4),
        "ranking_mrr": round(float(np.mean(mrrs)), 4),
        "netsol_spearman_rho": round(rho, 4),
        "test_pairs": len(test_fit_rows),
        "netsol_val_pairs": len(netsol_val),
    }


def run_train_worker(args: argparse.Namespace) -> None:
    import torch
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

    train_ds = load_from_disk(str(args.dataset_cache))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SentenceTransformer(args.base_model)
    model.max_seq_length = 384

    train_loss = MultipleNegativesRankingLoss(model)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        learning_rate=args.lr,
        warmup_steps=0.1,
        fp16=(device == "cuda"),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="no",
        logging_steps=25,
        report_to="none",
        dataloader_num_workers=2,
        dataloader_drop_last=True,
        ddp_find_unused_parameters=True,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        loss=train_loss,
    )
    trainer.train()

    if int(os.environ.get("RANK", "0")) == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(args.output_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ResumeIQ Bi-Encoder contrastively.")
    parser.add_argument("--base-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--output-dir", type=Path, default=Path("./resumeiq-bge-small-v1"))
    parser.add_argument("--metrics-out", type=Path, default=Path("./eval_metrics.json"))
    parser.add_argument("--dataset-cache", type=Path, default=Path("/tmp/resumeiq_train_ds"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--train-worker", action="store_true")
    args = parser.parse_args()

    if args.train_worker:
        run_train_worker(args)
        return

    _ensure_dependencies()

    import shutil

    import torch
    from sentence_transformers import SentenceTransformer

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device = "cuda" if gpu_count > 0 else "cpu"
    print(f"Device: {device} | GPUs detected: {gpu_count} | Base model: {args.base_model}")

    train_ds, test_fit_rows, netsol_val = build_training_examples()
    print(f"Built {len(train_ds)} contrastive triplets | Test fit: {len(test_fit_rows)} | Netsol val: {len(netsol_val)}")

    args.dataset_cache.parent.mkdir(parents=True, exist_ok=True)
    if args.dataset_cache.exists():
        shutil.rmtree(args.dataset_cache)
    train_ds.save_to_disk(str(args.dataset_cache))

    base_cache_dir = Path("/tmp/resumeiq_base_bge")
    base_model = SentenceTransformer(args.base_model, device=device)
    base_model.max_seq_length = 384
    base_model.save_pretrained(str(base_cache_dir))

    print("Evaluating baseline model...")
    base_metrics = evaluate_model(base_model, test_fit_rows, netsol_val)
    print("Baseline metrics:", json.dumps(base_metrics, indent=2))
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    worker_args = [
        "--train-worker",
        "--base-model",
        str(base_cache_dir),
        "--output-dir",
        str(args.output_dir),
        "--dataset-cache",
        str(args.dataset_cache),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
    ]

    trained_ok = False
    if gpu_count > 1:
        print(f"Launching torchrun DDP across {gpu_count} GPUs...")
        ret = subprocess.run(["torchrun", f"--nproc_per_node={gpu_count}", __file__, *worker_args])
        trained_ok = ret.returncode == 0
        if not trained_ok:
            print("Multi-GPU torchrun exited non-zero; falling back cleanly to single GPU.")

    if not trained_ok:
        env = dict(os.environ)
        if gpu_count >= 1:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        subprocess.check_call([sys.executable, __file__, *worker_args], env=env)

    ckpt_dir = args.output_dir / "checkpoints"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)

    print("Evaluating fine-tuned model...")
    ft_model = SentenceTransformer(str(args.output_dir), device=device)
    ft_model.max_seq_length = 384
    ft_metrics = evaluate_model(ft_model, test_fit_rows, netsol_val)
    print("Fine-tuned metrics:", json.dumps(ft_metrics, indent=2))

    report = {
        "base_model": args.base_model,
        "gpu_count": gpu_count,
        "train_triplets": len(train_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "baseline": base_metrics,
        "fine_tuned": ft_metrics,
    }
    args.metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved model to {args.output_dir} and metrics to {args.metrics_out}")


if __name__ == "__main__":
    if os.path.exists("/kaggle/working") and len(sys.argv) == 1:
        sys.argv.extend(
            [
                "--output-dir",
                "/kaggle/working/resumeiq-bge-small-v1",
                "--metrics-out",
                "/kaggle/working/eval_metrics.json",
                "--dataset-cache",
                "/tmp/resumeiq_train_ds",
                "--epochs",
                "3",
                "--batch-size",
                "32",
            ]
        )
    main()
