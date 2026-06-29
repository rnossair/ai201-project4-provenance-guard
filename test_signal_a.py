"""
M3 verification: pass known extremes into compute_signal_a() and assert
the raw scores are quantifiably different before wiring to the endpoint.
"""
from signals.perplexity_burstiness import compute_signal_a

AI_TEXT = (
    "Artificial intelligence has fundamentally transformed the landscape of modern "
    "technology. Machine learning algorithms enable systems to process vast amounts "
    "of data efficiently and accurately. Natural language processing capabilities "
    "allow AI models to understand and generate human language with remarkable "
    "precision. These advancements have created numerous opportunities across various "
    "industries and sectors. Organizations are increasingly adopting AI solutions to "
    "optimize their operational workflows and enhance productivity."
)

HUMAN_TEXT = (
    "I don't even know where to start. Yesterday was just... a lot. My sister called "
    "at 7am (7am!) and somehow I ended up agreeing to help her move furniture. Three "
    "hours later I'm covered in sweat and there's a couch stuck in a doorway. Classic. "
    "But honestly? Worth it. We ordered pizza after and talked for like four hours "
    "straight. Haven't done that in months. Maybe years? Life gets weird."
)

print("=== AI Text ===")
ai_scores = compute_signal_a(AI_TEXT)
print(f"  Perplexity   : {ai_scores['perplexity']}  (expect: LOW)")
print(f"  Burstiness CV: {ai_scores['burstiness_cv']}  (expect: LOW)\n")

print("=== Human Text ===")
human_scores = compute_signal_a(HUMAN_TEXT)
print(f"  Perplexity   : {human_scores['perplexity']}  (expect: HIGH)")
print(f"  Burstiness CV: {human_scores['burstiness_cv']}  (expect: HIGH)\n")

assert human_scores["perplexity"] > ai_scores["perplexity"], \
    "FAIL: human text should have higher perplexity than AI text"
assert human_scores["burstiness_cv"] > ai_scores["burstiness_cv"], \
    "FAIL: human text should have higher burstiness than AI text"

print("PASS: both signals differentiate AI vs human text correctly.")
