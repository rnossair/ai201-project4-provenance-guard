import logging
import math

import nltk
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

nltk.download("punkt_tab", quiet=True)

logger = logging.getLogger(__name__)

# Load once at module import — reused across all requests.
_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
_model = GPT2LMHeadModel.from_pretrained("gpt2")
_model.eval()


def compute_perplexity(text: str) -> float:
    """
    True token-level perplexity using GPT-2.
    Lower = more predictable word choices = stronger AI signal.
    Input is truncated to GPT-2's 1024-token context limit.
    """
    encodings = _tokenizer(
        text, return_tensors="pt", truncation=True, max_length=1024
    )
    input_ids = encodings["input_ids"]

    with torch.no_grad():
        loss = _model(input_ids, labels=input_ids).loss

    return round(math.exp(loss.item()), 4)


def compute_burstiness(text: str) -> float:
    """
    Coefficient of variation (std / mean) of per-sentence word counts.
    Higher = more length variation = stronger human signal.
    Returns 0.0 for single-sentence inputs (no variation measurable).
    """
    sentences = nltk.sent_tokenize(text)
    if len(sentences) < 2:
        return 0.0

    lengths = np.array([len(s.split()) for s in sentences], dtype=float)
    mean = lengths.mean()
    if mean == 0:
        return 0.0

    return round(float(lengths.std() / mean), 4)


def compute_signal_a(text: str) -> dict:
    """
    Signal A: Statistical Text Properties.
    Returns raw scores — calibration happens downstream in M4.
    """
    perplexity = compute_perplexity(text)
    burstiness_cv = compute_burstiness(text)

    logger.info("Signal A | perplexity=%.4f | burstiness_cv=%.4f", perplexity, burstiness_cv)

    return {
        "perplexity": perplexity,
        "burstiness_cv": burstiness_cv,
    }
