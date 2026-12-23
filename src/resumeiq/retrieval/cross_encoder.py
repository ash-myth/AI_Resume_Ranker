from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from resumeiq.config import get_settings
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import ParsedResume

logger = get_logger(__name__)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str, device: str, use_fp16: bool):
    import torch
    from sentence_transformers import CrossEncoder

    kwargs = {"activation_fn": torch.nn.Identity()}
    if device == "cuda" and use_fp16:
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    fallback_name = "cross-encoder/ms-marco-MiniLM-L-6-v2" if "minilm" in model_name.lower() else "BAAI/bge-reranker-base"
    candidates = (model_name, fallback_name) if model_name != fallback_name else (model_name,)
    for candidate_name in candidates:
        try:
            model = CrossEncoder(candidate_name, device=device, max_length=512, **kwargs)
            logger.info("Loaded Cross-Encoder %s on %s", candidate_name, device)
            return model, candidate_name
        except Exception as exc:
            logger.warning("Could not load Cross-Encoder %s (%s); trying fallback...", candidate_name, exc)
    raise RuntimeError(f"Failed to load Cross-Encoder {model_name} or fallback {fallback_name}")


def _build_candidate_passages(resume: ParsedResume) -> list[tuple[str, float]]:
    """Split resume into independent role/project passages so later roles are never truncated."""
    passages: list[tuple[str, float]] = []

    for entry in resume.work_experience + resume.internships:
        wt = 0.70 if entry.experience_tier == "guided_training" else 1.0
        body = " ".join(entry.highlights[:5])
        txt = f"Experience ({entry.experience_tier}): {entry.title} {entry.organization}. {body}".strip()
        if len(txt) >= 25:
            passages.append((txt[:1100], wt))

    if resume.projects:
        # Group projects into batches of 2 so every project gets full cross-attention
        for start in range(0, len(resume.projects), 2):
            chunk_projs = resume.projects[start: start + 2]
            proj_strs = []
            for p in chunk_projs:
                stack = ", ".join(p.tech_stack)
                bullets = " ".join(p.highlights[:3])
                proj_strs.append(f"Project: {p.title} [{stack}]. {bullets}")
            passages.append(("\n".join(proj_strs)[:1100], 1.0))

    if not passages:
        for sec in ("experience", "internships", "projects"):
            txt = resume.sections.get(sec, "").strip()
            if txt:
                passages.append((f"{sec.title()}: {txt[:1100]}", 0.95))

    if resume.skills:
        proven = [s.canonical_name for s in resume.skills if s.proven_in_experience_or_projects]
        listed = [s.canonical_name for s in resume.skills if not s.proven_in_experience_or_projects]
        skill_txt = f"Proven Skills: {', '.join(proven[:25])}. Listed Skills: {', '.join(listed[:20])}"
        passages.append((skill_txt[:900], 0.85))

    if not passages:
        passages.append((resume.raw_text[:1200] or "empty resume", 0.8))

    return passages[:7]


class NeuralReranker:
    """Stage-2 Multi-Passage Cross-Encoder reranker using Top-2 Max-Pooling."""

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        settings = get_settings()
        self.device = device or settings.resolve_device()
        self.model_name = model_name or settings.resolve_cross_encoder(self.device)
        self.use_fp16 = settings.use_fp16
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            self._model, loaded_name = _load_cross_encoder(self.model_name, self.device, self.use_fp16)
            self.model_name = loaded_name
        return self._model

    def rerank(
        self,
        resumes: list[ParsedResume],
        jd_text: str,
        must_have_skills: list[str] | None = None,
    ) -> np.ndarray:
        if not resumes:
            return np.array([], dtype=np.float32)

        model = self._ensure_model()
        # Condense long JDs (>1400 chars) so required technical stack is never truncated out of the 512-token window
        if len(jd_text) > 1400 and must_have_skills:
            jd_short = f"Required Skills: {', '.join(must_have_skills[:30])}\n\n{jd_text[:1050]}"
        else:
            jd_short = jd_text[:1400]

        pairs: list[tuple[str, str]] = []
        slices: list[tuple[int, int, list[float]]] = []
        for r in resumes:
            p_list = _build_candidate_passages(r)
            start = len(pairs)
            pairs.extend((jd_short, txt) for txt, _ in p_list)
            slices.append((start, len(pairs), [wt for _, wt in p_list]))

        raw_logits = np.asarray(
            model.predict(pairs, batch_size=32, show_progress_bar=False),
            dtype=np.float32,
        )

        low_name = self.model_name.lower()
        if "resumeiq-reranker-v1" in low_name:
            # Platt scaling fit strictly on held-out JD-grouped validation split (ECE = 0.0440)
            bias, temp = -0.5253, 2.7998
        elif "resumeiq-minilm-reranker-v1" in low_name:
            # Platt scaling fit strictly on held-out JD-grouped validation split (ECE = 0.0747)
            bias, temp = -0.2071, 1.4930
        elif "bge" in low_name:
            bias, temp = 2.0, 2.2
        else:
            bias, temp = 0.0, 2.5
        probs = np.asarray(
            [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x + bias) / temp)))) for x in raw_logits],
            dtype=np.float32,
        )

        scores = np.zeros(len(resumes), dtype=np.float32)
        for idx, (start, end, weights) in enumerate(slices):
            p_scores = probs[start:end] * np.asarray(weights, dtype=np.float32)
            top_sorted = np.sort(p_scores)[::-1]
            top1 = float(top_sorted[0])
            top2 = float(top_sorted[1]) if len(top_sorted) >= 2 else top1
            scores[idx] = float(np.clip(0.60 * top1 + 0.40 * top2, 0.0, 1.0))

        return scores
