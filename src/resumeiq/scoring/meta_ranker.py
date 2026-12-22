from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from resumeiq.config import PROJECT_ROOT
from resumeiq.logging_utils import get_logger
from resumeiq.schemas import SeniorityTier

logger = get_logger(__name__)

DEFAULT_META_RANKER_PATH = PROJECT_ROOT / "data" / "meta_ranker_weights.json"


class MetaRankerArtifact(BaseModel):
    """Serializable weights and calibration parameters for the Stage-3 meta-ranker."""

    version: str = "1.0"
    trained_on: str = ""
    cv_metrics: dict[str, Any] = Field(default_factory=dict)
    temperature: float = 1.0
    bias: float = 0.0
    weights_by_tier: dict[str, dict[str, float]] = Field(default_factory=dict)
    default_weights: dict[str, float] = Field(default_factory=dict)
    raw_additive: bool = True


class CalibratedMetaRanker:
    """Non-negative additive meta-ranker with optional sigmoid temperature calibration."""

    def __init__(self, artifact: MetaRankerArtifact) -> None:
        self.artifact = artifact

    def weights_for_tier(self, tier: SeniorityTier) -> dict[str, float]:
        """Return normalized non-negative feature weights for the requested seniority tier."""
        raw = self.artifact.weights_by_tier.get(tier) or self.artifact.default_weights
        clipped = {k: max(0.0, float(v)) for k, v in raw.items()}
        total = sum(clipped.values())
        if total <= 1e-12:
            if not clipped:
                return {}
            uniform = 1.0 / len(clipped)
            return {k: uniform for k in clipped}
        return {k: v / total for k, v in clipped.items()}

    def score(
        self,
        features: dict[str, float],
        tier: SeniorityTier,
        apply_calibration: bool | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Score a candidate feature dict and return (final_score, additive_contributions)."""
        norm_w = self.weights_for_tier(tier)
        contributions = {k: round(norm_w.get(k, 0.0) * float(val), 4) for k, val in features.items()}
        raw_sum = sum(contributions.values())

        use_sigmoid = (not self.artifact.raw_additive) if apply_calibration is None else apply_calibration
        if not use_sigmoid:
            final_score = round(min(max(raw_sum, 0.0), 1.0), 4)
            return final_score, contributions

        temp = max(float(self.artifact.temperature), 1e-4)
        logit = (raw_sum + float(self.artifact.bias)) / temp
        clamped_logit = max(min(logit, 30.0), -30.0)
        calibrated = 1.0 / (1.0 + math.exp(-clamped_logit))
        final_score = round(min(max(calibrated, 0.0), 1.0), 4)

        if raw_sum > 1e-9:
            scale = final_score / raw_sum
            contributions = {k: round(v * scale, 4) for k, v in contributions.items()}
        elif contributions:
            # No positive signal to apportion across; keep contributions zeroed cleanly
            contributions = {k: 0.0 for k in contributions}

        return final_score, contributions


def load_meta_ranker(path: Path | str | None = None) -> CalibratedMetaRanker | None:
    """Load and validate CalibratedMetaRanker from JSON, returning None if absent or invalid."""
    target = Path(path) if path is not None else DEFAULT_META_RANKER_PATH
    if not target.exists():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        artifact = MetaRankerArtifact.model_validate(payload)
        if not artifact.default_weights and not artifact.weights_by_tier:
            logger.warning("Meta-ranker artifact at %s has no weights; falling back to heuristic.", target)
            return None
        return CalibratedMetaRanker(artifact)
    except Exception as exc:
        logger.warning("Could not load meta-ranker artifact at %s (%s); falling back to heuristic.", target, exc)
        return None
