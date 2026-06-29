"""
M4 verification: confirm the scoring pipeline matches planning.md thresholds.

  AI_GENERATED   : confidence >= 0.75
  UNCERTAIN      : 0.40 <= confidence < 0.75
  VERIFIED_HUMAN : confidence < 0.40

Two test layers:
  1. Mocked signal extremes — unit-tests the math in isolation.
  2. Real texts run through the full signal stack — integration check.
"""

from scoring import compute_confidence
from signals.perplexity_burstiness import compute_signal_a
from signals.ngram_anchoring import compute_signal_b

# ---------------------------------------------------------------------------
# Layer 1: mocked extremes
# ---------------------------------------------------------------------------

def _score(perplexity, burstiness_cv, anchoring_score):
    return compute_confidence(
        {"perplexity": perplexity, "burstiness_cv": burstiness_cv},
        {"anchoring_score": anchoring_score},
    )


print("=== Layer 1: mocked signal extremes ===\n")

# Strong AI signal: low perplexity, uniform sentences, high phrase repetition
ai = _score(perplexity=20, burstiness_cv=0.05, anchoring_score=0.80)
print(f"[AI extreme]     confidence={ai['confidence']}  label={ai['attribution']}")
assert ai["confidence"] >= 0.75, f"FAIL: expected >= 0.75, got {ai['confidence']}"
assert ai["attribution"] == "AI_GENERATED"

# Strong human signal: high perplexity, varied sentences, low phrase repetition
human = _score(perplexity=200, burstiness_cv=0.90, anchoring_score=0.01)
print(f"[Human extreme]  confidence={human['confidence']}  label={human['attribution']}")
assert human["confidence"] < 0.40, f"FAIL: expected < 0.40, got {human['confidence']}"
assert human["attribution"] == "VERIFIED_HUMAN"

# Midpoint: all signals at their inflection points → should land in UNCERTAIN
mid = _score(perplexity=70, burstiness_cv=0.40, anchoring_score=0.30)
print(f"[Midpoint]       confidence={mid['confidence']}  label={mid['attribution']}")
assert 0.40 <= mid["confidence"] < 0.75, f"FAIL: expected UNCERTAIN band, got {mid['confidence']}"
assert mid["attribution"] == "UNCERTAIN"

print("\nLayer 1 PASSED\n")

# ---------------------------------------------------------------------------
# Layer 2: real texts through the full pipeline
# ---------------------------------------------------------------------------

AI_TEXT = (
    "Artificial intelligence has fundamentally transformed the landscape of modern "
    "technology. Machine learning algorithms enable systems to process vast amounts "
    "of data efficiently and accurately. Natural language processing capabilities "
    "allow AI models to understand and generate human language with remarkable "
    "precision. These advancements have created numerous opportunities across various "
    "industries and sectors. Organizations are increasingly adopting AI solutions to "
    "optimize their operational workflows and enhance productivity. The integration "
    "of artificial intelligence continues to reshape how businesses operate and "
    "deliver value to their customers and stakeholders."
)

HUMAN_TEXT = (
    "I don't even know where to start. Yesterday was just... a lot. My sister called "
    "at 7am (7am!) and somehow I ended up agreeing to help her move furniture. Three "
    "hours later I'm covered in sweat and there's a couch stuck in a doorway. Classic. "
    "But honestly? Worth it. We ordered pizza after and talked for like four hours "
    "straight. Haven't done that in months. Maybe years? Life gets weird like that "
    "sometimes — you're so busy grinding that you forget to actually just sit and "
    "exist with someone you love. Anyway. Today I need to actually do my laundry."
)

print("=== Layer 2: real text pipeline ===\n")

ai_s1 = compute_signal_a(AI_TEXT)
ai_s2 = compute_signal_b(AI_TEXT)
ai_result = compute_confidence(ai_s1, ai_s2)
print(f"[AI text]    perplexity={ai_s1['perplexity']}  burstiness={ai_s1['burstiness_cv']}  "
      f"anchoring={ai_s2['anchoring_score']}  → confidence={ai_result['confidence']}  label={ai_result['attribution']}")

h_s1 = compute_signal_a(HUMAN_TEXT)
h_s2 = compute_signal_b(HUMAN_TEXT)
h_result = compute_confidence(h_s1, h_s2)
print(f"[Human text] perplexity={h_s1['perplexity']}  burstiness={h_s1['burstiness_cv']}  "
      f"anchoring={h_s2['anchoring_score']}  → confidence={h_result['confidence']}  label={h_result['attribution']}")

assert h_result["confidence"] < ai_result["confidence"], \
    "FAIL: human text should score lower (less AI-like) than AI text"

assert ai_result["confidence"] > h_result["confidence"], \
    "FAIL: AI text confidence should exceed human text confidence"

print("\nLayer 2 PASSED — signals differentiate AI vs human text.")
