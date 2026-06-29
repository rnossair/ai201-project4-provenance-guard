"""
Transparency label generation — three variants from planning.md.

Thresholds:
  AI_GENERATED   : confidence >= 0.75
  UNCERTAIN      : 0.40 <= confidence < 0.75
  VERIFIED_HUMAN : confidence < 0.40
"""

_VARIANTS = {
    "AI_GENERATED": {
        "label":       "AI_GENERATED",
        "title":       "AI-Generated Content",
        "description": "High-certainty match for automated writing patterns and uniform structure.",
        "ui_treatment": "warning",
        "ui_color_hint": "red-orange",
    },
    "VERIFIED_HUMAN": {
        "label":       "VERIFIED_HUMAN",
        "title":       "Verified Human",
        "description": "Highly dynamic text structure characteristic of human variation.",
        "ui_treatment": "success",
        "ui_color_hint": "green-gray",
    },
    "UNCERTAIN": {
        "label":       "UNCERTAIN",
        "title":       "Unverified Copy",
        "description": (
            "Inconclusive patterns detected. This text displays a mix of "
            "human-like variation and automated editing structures."
        ),
        "ui_treatment": "informational",
        "ui_color_hint": "amber-yellow",
    },
}


def generate_label(confidence: float) -> dict:
    """
    Maps a calibrated confidence score to the matching transparency label variant.
    Returns a copy so callers cannot mutate the canonical variant dict.
    """
    if confidence >= 0.75:
        key = "AI_GENERATED"
    elif confidence < 0.40:
        key = "VERIFIED_HUMAN"
    else:
        key = "UNCERTAIN"
    return dict(_VARIANTS[key])
