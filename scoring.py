"""
Confidence scoring pipeline (M4).

Pipeline per planning.md:
  Step 1 — Normalize each raw metric to [0, 1] via logistic sigmoid.
  Step 2 — Weighted ensemble of all normalized signals.
  Step 3 — Platt scaling calibration pass.
  Step 4 — Threshold map → transparency label.

Label thresholds (from planning.md):
  AI_GENERATED   : calibrated >= 0.75
  UNCERTAIN      : 0.40 <= calibrated < 0.75
  VERIFIED_HUMAN : calibrated < 0.40
"""

import logging
import math

logger = logging.getLogger(__name__)

# --- Label thresholds (must match planning.md exactly) ---
_THRESHOLD_AI    = 0.75
_THRESHOLD_HUMAN = 0.40

# --- Signal weights (by text length bucket) ---
# N-gram anchoring is only reliable on longer texts where phrase repetition
# can actually accumulate. For short texts, perplexity carries more weight.
def _weights(word_count: int) -> tuple:
    if word_count < 150:
        return 0.55, 0.30, 0.15   # anchoring near-flat; give burstiness more weight
    if word_count < 500:
        return 0.45, 0.20, 0.35
    return 0.40, 0.20, 0.40       # original weights; anchoring fully reliable

# --- Platt scaling parameters ---
# A > 1 stretches the sigmoid, pushing scores toward 0 and 1.
# B shifts the midpoint. These defaults are reasonable priors;
# they should be fitted on a labeled validation set in production.
_PLATT_A = 6.0
_PLATT_B = -3.0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# --- Step 1: per-signal normalizers ---

def _norm_perplexity(perplexity: float) -> float:
    """
    Lower GPT-2 perplexity = more predictable = higher P(AI).
    Inflection at 70 (empirical midpoint separating AI/human corpora).
    """
    return _sigmoid((70.0 - perplexity) / 30.0)


def _norm_burstiness(cv: float) -> float:
    """
    Lower sentence-length CV = more uniform = higher P(AI).
    Inflection at 0.40.
    """
    return _sigmoid((0.40 - cv) / 0.15)


def _norm_anchoring(anchoring_score: float) -> float:
    """
    Higher n-gram repetition = more templated = higher P(AI).
    Inflection at 0.30.
    """
    return _sigmoid((anchoring_score - 0.30) / 0.15)


def _platt_calibrate(raw_ensemble: float) -> float:
    """Step 3: Platt scaling — secondary logistic pass over ensemble output."""
    return _sigmoid(_PLATT_A * raw_ensemble + _PLATT_B)


def _label(calibrated: float) -> str:
    """Step 4: threshold map from planning.md."""
    if calibrated >= _THRESHOLD_AI:
        return "AI_GENERATED"
    if calibrated < _THRESHOLD_HUMAN:
        return "VERIFIED_HUMAN"
    return "UNCERTAIN"


def compute_confidence(signal_a: dict, signal_b: dict) -> dict:
    """
    Full scoring pipeline.

    Accepts raw signal dicts from compute_signal_a() and compute_signal_b().
    Returns calibrated confidence score (0.0–1.0), transparency label, and
    a breakdown of intermediate values for audit/debug.
    """
    w_perp, w_burst, w_anchor = _weights(signal_b.get("word_count", 500))

    p_perp   = _norm_perplexity(signal_a["perplexity"])
    p_burst  = _norm_burstiness(signal_a["burstiness_cv"])
    p_anchor = _norm_anchoring(signal_b["anchoring_score"])

    raw_ensemble = (
        w_perp  * p_perp +
        w_burst * p_burst +
        w_anchor * p_anchor
    )

    calibrated = round(_platt_calibrate(raw_ensemble), 4)
    attribution = _label(calibrated)

    logger.info(
        "Scoring | p_perp=%.3f | p_burst=%.3f | p_anchor=%.3f | "
        "ensemble=%.3f | calibrated=%.4f | label=%s",
        p_perp, p_burst, p_anchor, raw_ensemble, calibrated, attribution,
    )

    return {
        "confidence":  calibrated,
        "attribution": attribution,
        "breakdown": {
            "p_perplexity":  round(p_perp, 4),
            "p_burstiness":  round(p_burst, 4),
            "p_anchoring":   round(p_anchor, 4),
            "raw_ensemble":  round(raw_ensemble, 4),
        },
    }
