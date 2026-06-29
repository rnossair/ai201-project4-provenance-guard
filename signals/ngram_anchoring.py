import logging
from collections import Counter

import nltk
from nltk import ngrams
from nltk.tokenize import word_tokenize

nltk.download("punkt_tab", quiet=True)

logger = logging.getLogger(__name__)


def _repetition_ratio(tokens: list, n: int) -> float:
    """
    Fraction of n-grams that appear more than once.
    0.0 = every n-gram is unique; 1.0 = every n-gram is a repeat.
    """
    grams = list(ngrams(tokens, n))
    if not grams:
        return 0.0
    counts = Counter(grams)
    repeated_instances = sum(count - 1 for count in counts.values())
    return repeated_instances / len(grams)


def compute_signal_b(text: str) -> dict:
    """
    Signal B: N-Gram Anchoring.

    Measures phrase-level repetition across 2, 3, and 4-gram windows.
    AI text over-indexes on fixed syntactic templates, producing higher
    repetition at longer n-gram lengths. Longer n-grams are weighted more
    heavily because repeating a 4-gram is far more diagnostic than a bigram.

    Returns anchoring_score in [0, 1]. Higher = more repetitive = stronger AI signal.
    """
    tokens = word_tokenize(text.lower())

    bigram_rep  = _repetition_ratio(tokens, 2)
    trigram_rep = _repetition_ratio(tokens, 3)
    fourgram_rep = _repetition_ratio(tokens, 4)

    anchoring_score = round(
        0.20 * bigram_rep + 0.35 * trigram_rep + 0.45 * fourgram_rep, 4
    )

    logger.info(
        "Signal B | 2g=%.4f | 3g=%.4f | 4g=%.4f | anchoring=%.4f",
        bigram_rep, trigram_rep, fourgram_rep, anchoring_score,
    )

    return {
        "bigram_repetition":  round(bigram_rep, 4),
        "trigram_repetition": round(trigram_rep, 4),
        "fourgram_repetition": round(fourgram_rep, 4),
        "anchoring_score":    anchoring_score,
        "word_count":         len(tokens),
    }
