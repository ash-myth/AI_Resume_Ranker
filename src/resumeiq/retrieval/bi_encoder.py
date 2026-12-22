from __future__ import annotations

from functools import lru_cache

import numpy as np

from resumeiq.config import get_settings
from resumeiq.extraction.gliner_extractor import normalize_skill_key
from resumeiq.logging_utils import get_logger
from resumeiq.retrieval.cache import get_embedding_cache
from resumeiq.schemas import EvidenceBullet, ParsedResume, RequirementAlignment, SkillMatch

logger = get_logger(__name__)

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def _load_bi_encoder(model_name: str, fallback_name: str, device: str, use_fp16: bool):
    import torch
    from sentence_transformers import SentenceTransformer

    kwargs = {}
    if device == "cuda" and use_fp16:
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

    for candidate_name in (model_name, fallback_name):
        try:
            model = SentenceTransformer(candidate_name, device=device, **kwargs)
            logger.info("Loaded Bi-Encoder %s on %s", candidate_name, device)
            return model, candidate_name
        except Exception as exc:
            logger.warning("Could not load %s (%s); trying fallback...", candidate_name, exc)

    raise RuntimeError(f"Failed to load Bi-Encoder {model_name} or fallback {fallback_name}")


class SectionBiEncoder:
    """ColBERT-inspired requirement-to-bullet late-interaction retriever & semantic skill matcher."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        use_cache: bool = True,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.bi_encoder_model
        self.fallback_name = settings.fallback_bi_encoder_model
        self.device = device or settings.resolve_device()
        self.use_fp16 = settings.use_fp16
        self.skill_threshold = settings.semantic_skill_threshold
        self.use_cache = use_cache
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            self._model, loaded_name = _load_bi_encoder(
                self.model_name, self.fallback_name, self.device, self.use_fp16
            )
            self.model_name = loaded_name
        return self._model

    @staticmethod
    def _candidate_bullets(resume: ParsedResume) -> list[EvidenceBullet]:
        if resume.evidence_bullets:
            return resume.evidence_bullets
        fallback_txt = resume.sections.get("skills") or resume.raw_text[:1500] or "empty"
        return [EvidenceBullet(text=fallback_txt[:450], section="general", weight=0.6)]

    def score_with_alignments(
        self,
        resumes: list[ParsedResume],
        requirements: list[str],
    ) -> tuple[np.ndarray, list[list[RequirementAlignment]]]:
        """Compute Requirement-to-Bullet MaxSim scores and return top matched evidence pairs."""
        if not resumes:
            return np.array([], dtype=np.float32), []

        req_clauses = [r for r in requirements if r.strip()] or ["relevant experience"]
        model = self._ensure_model()

        is_bge = "bge" in self.model_name.lower() or "resumeiq" in self.model_name.lower()
        prefixed_reqs = [f"{_BGE_QUERY_PREFIX}{q}" if is_bge else q for q in req_clauses]

        all_bullet_texts: list[str] = []
        cand_bullets_list: list[list[EvidenceBullet]] = []
        slices: list[tuple[int, int]] = []

        for r in resumes:
            b_list = self._candidate_bullets(r)
            cand_bullets_list.append(b_list)
            start = len(all_bullet_texts)
            all_bullet_texts.extend(b.text for b in b_list)
            slices.append((start, len(all_bullet_texts)))

        all_texts = prefixed_reqs + all_bullet_texts
        if self.use_cache:
            encoded = get_embedding_cache().get_or_encode(
                model,
                self.model_name,
                all_texts,
                batch_size=32,
            )
        else:
            encoded = model.encode(
                all_texts,
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        req_vecs = encoded[: len(req_clauses)]
        bullet_vecs = encoded[len(req_clauses):]

        scores = np.zeros(len(resumes), dtype=np.float32)
        alignments_out: list[list[RequirementAlignment]] = []

        lo_cal = 0.34 if is_bge else 0.16
        hi_cal = 0.80 if is_bge else 0.72

        for idx, (start, end) in enumerate(slices):
            c_vecs = bullet_vecs[start:end]
            c_bullets = cand_bullets_list[idx]
            weights = np.asarray([b.weight for b in c_bullets], dtype=np.float32)

            raw_sim_mat = np.dot(req_vecs, c_vecs.T)
            weighted_sim_mat = raw_sim_mat * weights[None, :]

            best_bullet_indices = np.argmax(weighted_sim_mat, axis=1)
            best_sims = weighted_sim_mat[np.arange(len(req_clauses)), best_bullet_indices]
            mean_maxsim = float(best_sims.mean())
            calibrated = (mean_maxsim - lo_cal) / (hi_cal - lo_cal)
            scores[idx] = float(np.clip(calibrated, 0.0, 1.0))

            cand_aligns: list[RequirementAlignment] = []
            for req_i, b_i in enumerate(best_bullet_indices):
                b_obj = c_bullets[int(b_i)]
                cand_aligns.append(
                    RequirementAlignment(
                        requirement=req_clauses[req_i],
                        matched_bullet=b_obj.text,
                        section=b_obj.section,
                        similarity=round(float(raw_sim_mat[req_i, int(b_i)]), 3),
                    )
                )
            cand_aligns.sort(key=lambda a: a.similarity, reverse=True)
            alignments_out.append(cand_aligns[:5])

        return scores, alignments_out

    def match_skills_semantically(
        self,
        jd_skills: list[str],
        cand_skills: list[SkillMatch],
        substantive_text: str,
    ) -> tuple[list[str], list[str], list[str], list[str], float]:
        """Match JD skills to candidate skills via exact/substring OR dense semantic similarity."""
        if not jd_skills:
            return [], [], [], [], 1.0

        cand_by_key = {normalize_skill_key(s.canonical_name): s for s in cand_skills}
        sub_norm = normalize_skill_key(substantive_text)

        matched: list[str] = []
        proven: list[str] = []
        listed_only: list[str] = []
        missing: list[str] = []
        unresolved_idx: list[int] = []

        for idx, jd_sk in enumerate(jd_skills):
            jk = normalize_skill_key(jd_sk)
            if not jk:
                continue
            # 1. Exact or token containment check
            direct_hit: SkillMatch | None = cand_by_key.get(jk)
            if direct_hit is None:
                for ck, cm in cand_by_key.items():
                    if len(jk) >= 3 and len(ck) >= 3 and (jk in ck.split() or ck in jk.split()):
                        direct_hit = cm
                        break

            if direct_hit is not None:
                matched.append(jd_sk)
                if direct_hit.proven_in_experience_or_projects or jk in sub_norm:
                    proven.append(jd_sk)
                else:
                    listed_only.append(jd_sk)
            elif len(jk) >= 3 and jk in sub_norm:
                matched.append(jd_sk)
                proven.append(jd_sk)
            else:
                unresolved_idx.append(idx)

        # 2. Dense semantic matching for paraphrased skills (no hardcoded synonym table needed)
        if unresolved_idx and cand_skills:
            model = self._ensure_model()
            unresolved_names = [jd_skills[i] for i in unresolved_idx]
            cand_names = [s.canonical_name for s in cand_skills]
            skill_texts = unresolved_names + cand_names
            if self.use_cache:
                vecs = get_embedding_cache().get_or_encode(
                    model,
                    self.model_name,
                    skill_texts,
                    batch_size=32,
                )
            else:
                vecs = model.encode(
                    skill_texts,
                    batch_size=32,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            u_vecs = vecs[: len(unresolved_names)]
            c_vecs = vecs[len(unresolved_names):]
            sim_mat = np.dot(u_vecs, c_vecs.T)

            for r_i, orig_name in enumerate(unresolved_names):
                best_c = int(np.argmax(sim_mat[r_i]))
                best_sim = float(sim_mat[r_i, best_c])
                if best_sim >= self.skill_threshold:
                    matched.append(orig_name)
                    if cand_skills[best_c].proven_in_experience_or_projects:
                        proven.append(orig_name)
                    else:
                        listed_only.append(orig_name)
                else:
                    missing.append(orig_name)
        else:
            missing.extend(jd_skills[i] for i in unresolved_idx)

        proof_weighted = (len(proven) * 1.0 + len(listed_only) * 0.45) / max(1, len(jd_skills))
        return sorted(matched), sorted(proven), sorted(listed_only), sorted(missing), min(proof_weighted, 1.0)

    def score_candidates(self, resumes: list[ParsedResume], jd_text: str) -> np.ndarray:
        clauses = [c.strip() for c in jd_text.splitlines() if len(c.strip()) > 12] or [jd_text[:500]]
        scores, _ = self.score_with_alignments(resumes, clauses[:12])
        return scores
