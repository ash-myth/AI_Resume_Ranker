"""Phase 6 for ResumeIQ v4.1: Distill Super-Ensemble Teacher into CPU MiniLM Reranker.

Trains `cross-encoder/ms-marco-MiniLM-L-6-v2` (~22.7M params) against soft blended
probabilities saved in `data/super_teacher_probs.npz` (so even the CPU-only
Streamlit Community Cloud app gets a domain-trained, calibrated reranker).
Uses dynamic micro-batch padding and FP32 BCEWithLogitsLoss + RankNet pairwise loss
for fast, stable training on a 4 GB RTX 3050 or Kaggle T4.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import train_v4_kaggle as v4  # noqa: E402


def _ranknet_pairwise_loss(logits, targets, weights):
    import torch.nn.functional as F

    diff_y = targets.unsqueeze(1) - targets.unsqueeze(0)
    mask = diff_y > 0.2
    if not mask.any():
        return logits.sum() * 0.0
    diff_s = logits.unsqueeze(1) - logits.unsqueeze(0)
    pair_w = (weights.unsqueeze(1) * weights.unsqueeze(0))[mask]
    pair_l = F.softplus(-diff_s[mask])
    return (pair_l * pair_w).sum() / pair_w.sum().clamp_min(1e-6)


def _collate_dynamic(tokenizer, batch: list[tuple[str, str, float, float]], max_length: int):
    import torch

    enc = tokenizer(
        [x[0] for x in batch],
        [x[1] for x in batch],
        truncation="longest_first",
        max_length=max_length,
        padding=True,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )
    labels = torch.tensor([x[2] for x in batch], dtype=torch.float32)
    weights = torch.tensor([x[3] for x in batch], dtype=torch.float32)
    return enc, labels, weights


def main() -> None:
    load_dotenv()
    import torch
    import torch.nn.functional as F
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    parser = argparse.ArgumentParser(description="Distill super-ensemble teacher into MiniLM CPU reranker.")
    parser.add_argument("--base-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--teacher-probs", type=Path, default=_SCRIPT_DIR.parent / "data" / "super_teacher_probs.npz")
    parser.add_argument("--output-dir", type=Path, default=_SCRIPT_DIR / "kaggle_v4_output" / "resumeiq-minilm-reranker-v1")
    parser.add_argument("--metrics-out", type=Path, default=_SCRIPT_DIR.parent / "data" / "minilm_student_metrics.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--ranknet-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    v4._set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    if not args.teacher_probs.exists():
        raise FileNotFoundError(f"Teacher probs not found: {args.teacher_probs}. Run ensemble_v4_1.py first.")

    teacher_npz = np.load(args.teacher_probs, allow_pickle=False)
    blended_targets = teacher_npz["train_blended_target"].astype(np.float32)
    models_used = teacher_npz["models_used"].tolist()
    v4._log_step(f"Loaded super-teacher soft targets ({len(blended_targets)} rows, models={models_used})")

    splits = v4.build_splits(seed=args.seed)
    train_fit = splits["train_fit"]
    val_fit = splits["val_fit"]
    test_3class = splits["test_3class"]
    netsol_train = splits["netsol_train"]
    netsol_val = splits["netsol_val"]

    if len(blended_targets) != len(train_fit):
        raise ValueError(f"Target length mismatch: {len(blended_targets)} vs train_fit={len(train_fit)}")

    test_pools = v4.build_ranking_pools(test_3class, seed=args.seed, max_queries=100)
    val_pools = v4.build_ranking_pools(val_fit, seed=args.seed + 7, max_queries=60)

    train_items: list[tuple[str, str, float, float]] = []
    for r, soft_y in zip(train_fit, blended_targets, strict=True):
        wt = 1.4 if r.label >= 0.75 else 1.0
        train_items.append((r.jd_ce, r.res_ce, float(np.clip(soft_y, 0.02, 0.98)), wt))
    for r in netsol_train:
        train_items.append((r.jd_ce, r.res_ce, float(np.clip(r.label, 0.02, 0.98)), 1.2))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=1, ignore_mismatched_sizes=True
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_steps = max(1, (len(train_items) + args.batch_size - 1) // args.batch_size)
    total_opt_steps = max(1, args.epochs * ((n_steps + args.grad_accum - 1) // args.grad_accum))
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total_opt_steps * 0.1)), total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    best_score = -1e9
    best_info: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    v4._log_step(f"[MiniLM-Student] Training {args.base_model} on {device} | items={len(train_items)} | epochs={args.epochs} | bs={args.batch_size}x{args.grad_accum}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = list(train_items)
        rng.shuffle(shuffled)
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []

        for step, start in enumerate(range(0, len(shuffled), args.batch_size), start=1):
            batch = shuffled[start : start + args.batch_size]
            enc, labels, weights = _collate_dynamic(tokenizer, batch, args.max_length)
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            weights = weights.to(device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits.squeeze(-1)

            # Compute BCE and RankNet strictly in FP32 to avoid overflow
            logits_f = logits.float()
            bce = (F.binary_cross_entropy_with_logits(logits_f, labels, reduction="none") * weights).sum() / weights.sum().clamp_min(1e-6)
            rnk = _ranknet_pairwise_loss(logits_f, labels, weights) if args.ranknet_weight > 0 else logits_f.sum() * 0.0
            loss = bce + args.ranknet_weight * rnk

            scaler.scale(loss / args.grad_accum).backward()
            losses.append(float(loss.detach().cpu().item()))

            if step % args.grad_accum == 0 or start + args.batch_size >= len(shuffled):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        model.eval()
        val_stat = v4._quick_val_composite_ce(model, tokenizer, val_fit, val_pools, device, args.max_length, 64)
        ep_info = {"epoch": epoch, "train_loss": round(sum(losses) / max(1, len(losses)), 4), **val_stat}
        history.append(ep_info)
        v4._log_step(f"[MiniLM-Student] epoch {epoch}/{args.epochs} | {ep_info}")

        if val_stat["val_composite"] >= best_score:
            best_score = val_stat["val_composite"]
            best_info = ep_info
            model.save_pretrained(str(args.output_dir))
            tokenizer.save_pretrained(str(args.output_dir))

    del model, optimizer, scheduler, scaler
    v4._clear_cuda()

    # Final leak-free 4-suite evaluation of best checkpoint
    best_tok = AutoTokenizer.from_pretrained(str(args.output_dir))
    best_mod = AutoModelForSequenceClassification.from_pretrained(str(args.output_dir)).to(device)
    final_eval = v4.evaluate_cross_encoder(
        best_mod, best_tok, val_fit, test_3class, netsol_val, test_pools, val_pools, device=device, max_length=args.max_length, batch_size=64, seed=args.seed
    )
    del best_mod, best_tok
    v4._clear_cuda()

    payload = {
        "model_key": "resumeiq_minilm_reranker_v1",
        "base_model": args.base_model,
        "teacher_models": models_used,
        "elapsed_seconds": round(time.time() - t0, 1),
        "best_val": best_info,
        "history": history,
        "test": final_eval["test"],
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    v4._log_step(f"[MiniLM-Student] DONE in {payload['elapsed_seconds']}s | test={json.dumps(final_eval['test'])}")


if __name__ == "__main__":
    main()
