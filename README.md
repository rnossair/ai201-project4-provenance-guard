# Provenance Guard

An AI content attribution backend that accepts text submissions, scores them across two statistical signals, and returns a calibrated confidence score with a transparency label. Includes an audit log and an appeal workflow for contesting classifications.

---

## Endpoints

| Method | Route | Description |
|---|---|---|
| POST | `/submit` | Submit text for classification |
| POST | `/appeal` | File an appeal against a classification |
| GET | `/log` | Return recent audit log entries |

### `POST /submit`

```json
{
  "text": "Your text content here.",
  "creator_id": "user-123"
}
```

Response:
```json
{
  "content_id": "txt_a3f9c12b",
  "creator_id": "user-123",
  "confidence": 0.7843,
  "label": {
    "label": "AI_GENERATED",
    "title": "AI-Generated Content",
    "description": "High-certainty match for automated writing patterns and uniform structure.",
    "ui_treatment": "warning",
    "ui_color_hint": "red-orange"
  },
  "status": "classified"
}
```

### `POST /appeal`

```json
{
  "content_id": "txt_a3f9c12b",
  "account_id": "user-123",
  "submission_context": {
    "reason_category": "AI_ASSISTED_HUMAN_DIRECTED",
    "user_justification": "Written by hand. Grammarly used for proofreading only.",
    "domain_tags": ["academic_essay"]
  }
}
```

Response:
```json
{
  "appeal_id": "apl_d93f1200",
  "content_id": "txt_a3f9c12b",
  "status": "APPEAL_PENDING",
  "previous_status": "AI_GENERATED",
  "message": "Your appeal has been submitted and is under review."
}
```

---

## Setup

```bash
pip install -r requirements.txt
python app.py
```

GPT-2 model weights (~500 MB) download automatically on first run via HuggingFace and are cached locally.

---

## Detection Signals

### Why these signals?

The goal is to identify statistical patterns that are structural properties of the *generation process*, not properties of the subject matter. An AI writing about poetry and an AI writing about tax law should both look similar at the structural level, even though their topics are completely different.

**Signal A — GPT-2 Perplexity**

Perplexity measures how "surprised" a language model is by a sequence of tokens. When GPT-2 processes text token by token, it assigns a probability to each token given the preceding context. The cross-entropy loss of this prediction, exponentiated, is the perplexity score.

AI-generated text tends to draw from high-probability regions of the language distribution — the model picks words that "fit" the context in the most statistically expected way. GPT-2, having been trained on a similar distribution, finds these choices familiar and assigns low perplexity. Human writing is more idiosyncratic: people use unexpected word choices, unusual sentence constructions, and context-specific references that GPT-2 hasn't seen in that exact form. This surprises the model and raises perplexity.

We use GPT-2 specifically because perplexity requires access to token-level log probabilities at each position in the input text. Chat completion APIs return probabilities for *output* tokens only, not input tokens. GPT-2's inference is run locally via HuggingFace Transformers.

**Signal A — Burstiness (Sentence-Length Coefficient of Variation)**

Human writing has natural rhythmic variation. A writer might open with a short declarative sentence, expand into a long clause-heavy explanation, then close with a punchy fragment. AI text tends to produce sentences that are structurally parallel and similar in length — the model optimizes for fluent continuation, which produces a kind of stylistic uniformity.

We measure this as the coefficient of variation (`std / mean`) of per-sentence word counts. CV captures *relative* variation, so it's comparable across texts of different average lengths. A CV of 0.10 (very uniform) is characteristic of AI; a CV above 0.60 is characteristic of natural human prose.

**Signal B — N-Gram Anchoring**

AI systems over-index on phrase-level templates. Phrases like "it is important to note," "in conclusion," and "furthermore" appear at disproportionate rates. Even without obvious clichés, the syntactic structure of AI output tends to repeat: similar clause patterns, similar transition types, similar paragraph openings.

We measure this as the repetition ratio across 2, 3, and 4-gram windows — the fraction of n-grams that appear more than once in the text. Longer n-grams are weighted more heavily (4-gram weight: 0.45) because a repeated 4-gram is far more diagnostic than a repeated bigram. This signal is weak for short texts (< 150 words), where there simply aren't enough tokens for repetition to accumulate, so weights are adjusted by text length.

---

## Confidence Scoring

### Pipeline

The raw signal outputs are not directly comparable — GPT-2 perplexity can range from 5 to 500+, while burstiness CV ranges from 0 to 2 and anchoring from 0 to 1. The pipeline has four stages:

**Step 1 — Normalize each raw metric to [0, 1] via logistic sigmoid**

Each metric is transformed with a sigmoid function centered at an empirically chosen inflection point:

```
P(AI | perplexity) = sigmoid((70  − perplexity)  / 30  )
P(AI | burstiness) = sigmoid((0.4 − burstiness)  / 0.15)
P(AI | anchoring)  = sigmoid((anchoring − 0.3)   / 0.15)
```

The inflection point is where the signal is neutral — equally likely AI or human. At `perplexity = 70`, the sigmoid returns 0.5. At `perplexity = 20`, it returns ~0.85 (strongly AI). At `perplexity = 150`, it returns ~0.07 (strongly human).

**Step 2 — Length-adjusted weighted ensemble**

| Text length | Perplexity weight | Burstiness weight | Anchoring weight |
|---|---|---|---|
| < 150 words | 0.55 | 0.30 | 0.15 |
| 150–500 words | 0.45 | 0.20 | 0.35 |
| 500+ words | 0.40 | 0.20 | 0.40 |

Anchoring weight decreases for short texts because n-gram repetition cannot accumulate meaningfully in fewer than ~150 words. When anchoring is suppressed, the weight is redistributed to perplexity and burstiness, which remain reliable at all text lengths.

**Step 3 — Platt scaling calibration**

```
calibrated = sigmoid(6.0 × ensemble − 3.0)
```

The Platt parameters (A=6.0, B=−3.0) stretch the output away from the 0.5 midpoint. Without this step, most raw ensembles cluster between 0.40 and 0.65 and produce a flat, uninformative distribution. Platt scaling ensures that a clearly AI-indicating ensemble (>0.62) maps to a calibrated score above 0.75, and a clearly human-indicating ensemble (<0.47) maps below 0.40.

**Step 4 — Threshold map**

| Calibrated score | Label |
|---|---|
| ≥ 0.75 | `AI_GENERATED` |
| 0.40 – 0.74 | `UNCERTAIN` |
| < 0.40 | `VERIFIED_HUMAN` |

### Example submissions

**High-confidence case — AI-generated text:**

Input: *"Artificial intelligence has fundamentally transformed the landscape of modern technology. Machine learning algorithms enable systems to process vast amounts of data efficiently and accurately..."*

| Signal | Raw value | Normalized |
|---|---|---|
| GPT-2 perplexity | 19.22 | 0.8456 |
| Burstiness CV | 0.2143 | 0.7234 |
| N-gram anchoring | 0.0022 | 0.1222 |
| **Calibrated confidence** | | **0.7843** |
| **Label** | | **`AI_GENERATED`** |

**Lower-confidence case — lightly edited AI output:**

Input: *"I've been thinking a lot about remote work lately. There are genuine tradeoffs — flexibility and no commute on one side, isolation and blurred work-life boundaries on the other. Studies show productivity varies widely by individual and role type."*

| Signal | Raw value | Normalized |
|---|---|---|
| GPT-2 perplexity | 57.64 | 0.6016 |
| Burstiness CV | 0.3820 | 0.5300 |
| N-gram anchoring | 0.0000 | 0.1192 |
| **Calibrated confidence** | | **0.5116** |
| **Label** | | **`UNCERTAIN`** |

The difference: the lightly-edited text has higher perplexity (more human-sounding word choices) and nearly identical burstiness to the first-person framing. The system correctly identifies it as ambiguous.

### What would change in a real deployment

- **Calibration parameters would be fitted, not hardcoded.** The Platt scaling values (A=6.0, B=−3.0) are reasonable defaults, but they should be fitted on a labeled validation set via logistic regression on the ensemble outputs. Without this, the threshold cutoffs are not statistically guaranteed.
- **GPT-2 would be replaced with a larger or domain-adapted model.** GPT-2 (117M parameters) was trained in 2019. Modern AI (Claude, GPT-4) produces text that is statistically different from GPT-2's training distribution in subtle ways that reduce the perplexity gap. A fine-tuned detector or a more recent base model would improve signal quality.
- **Domain-specific calibration.** A confidence threshold that works for general prose will misfire on academic papers, legal briefs, and technical documentation — all of which have structural properties that overlap with AI output. A production system would apply separate calibration per content domain.

---

## Transparency Label Variants

Three label variants are returned depending on the calibrated confidence score.

### Variant 1 — High-Confidence AI (`AI_GENERATED`)

**Condition:** Calibrated confidence ≥ 0.75

**UI treatment:** Warning / Alert — Red or Orange accent

> **AI-Generated Content**
> *High-certainty match for automated writing patterns and uniform structure.*

### Variant 2 — High-Confidence Human (`VERIFIED_HUMAN`)

**Condition:** Calibrated confidence < 0.40

**UI treatment:** Success / Neutral — Green or Gray accent

> **Verified Human**
> *Highly dynamic text structure characteristic of human variation.*

### Variant 3 — Uncertain / Mixed (`UNCERTAIN`)

**Condition:** Calibrated confidence 0.40 – 0.74

**UI treatment:** Informational / Pending — Amber or Yellow accent

> **Unverified Copy**
> *Inconclusive patterns detected. This text displays a mix of human-like variation and automated editing structures.*

---

## Appeal Workflow

When a content owner disputes an `AI_GENERATED` or `UNCERTAIN` classification, they submit a `POST /appeal` request with a reason category and justification. The system transitions the content through the following state machine:

```
AI_GENERATED ──[submit appeal]──► APPEAL_PENDING
                                       │
                     ┌─────────────────┴─────────────────┐
                     ▼                                   ▼
             OVERRIDDEN_HUMAN                     FLAG_CONFIRMED
           (label suppressed)                 (label locked permanent)
```

Every state transition writes an immutable entry to the audit log (`APPEAL_INGESTION`, `STATE_MUTATION`). The original classification scores are never modified — only the content's visibility state changes.

---

## Audit Log

All classification entries are stored in SQLite (`audit.db`) and accessible via `GET /log`. Each entry contains:

| Field | Description |
|---|---|
| `timestamp` | ISO 8601 UTC with milliseconds |
| `content_id` | Unique submission identifier |
| `creator_id` | Submitter identifier (optional) |
| `attribution` | Transparency label at classification time |
| `confidence` | Calibrated score (0.0–1.0) |
| `llm_score` | Raw GPT-2 perplexity (Signal A) |
| `burstiness_cv` | Sentence-length coefficient of variation (Signal A) |
| `anchoring_score` | Weighted n-gram repetition score (Signal B) |
| `has_appeal` | 1 if an appeal has been filed for this content, 0 otherwise |
| `status` | `classified` for submission entries |

The table is append-only — no `UPDATE` or `DELETE` is ever issued, preserving the integrity of the original classification telemetry even after an appeal changes the public-facing label.

---

## Rate Limiting

Applied to `POST /submit` via Flask-Limiter (keyed by remote IP):

| Window | Limit | Reasoning |
|---|---|---|
| Per minute | 10 requests | Each submission runs a GPT-2 forward pass (~2–5s of CPU). A human writer submitting and revising makes 2–3 requests per minute at most — 10 allows headroom while blocking scripted flooding. |
| Per day | 100 requests | Generous for a single user; stops sustained automated scraping without affecting legitimate use. |

Exceeding either limit returns `HTTP 429 Too Many Requests`. Storage backend is in-memory (`memory://`), suitable for a single-process local deployment. A production system would use Redis so limits persist across restarts and scale across workers.

---

## Known Limitations

### Formal academic and technical writing produces false positives

Highly structured writing — academic papers, legal briefs, technical documentation, and standard operating procedures — scores as `AI_GENERATED` at elevated rates. This is not a calibration error; it is a property of the signals themselves.

GPT-2 assigns low perplexity to formal academic language because this genre is heavily represented in its training corpus (books, Wikipedia, web text). The model has strong priors for phrases like "has been extensively studied," "evidence suggests," and "it is hypothesized." Additionally, academic writing tends to have uniform sentence length — long, clause-heavy sentences throughout — which suppresses the burstiness signal. Both signals point toward AI simultaneously, even though the text is human-written.

No weight adjustment can fix this because the signals are not wrong about the structural properties of the text — the text genuinely does resemble AI output at the statistical level. A solution would require additional signals that capture properties academic writing does NOT share with AI output, such as citation density, domain-specific named-entity usage, or intertextual coherence patterns that reference prior work in specific ways.

In the meantime, academic and technical content categories should be flagged in the `domain_tags` field of appeal submissions, and reviewers should treat formal-register text with a higher prior toward human authorship.

---

## Spec Reflection

**One way the spec guided implementation**

The three-variant transparency label specification in the planning document — including the exact display text, UI color hints, and conditions — directly shaped the architecture of `labels.py`. Because the spec defined labels as a pure mapping from confidence score to a structured payload (title, description, UI treatment), the implementation became a clean function with no business logic: confidence in, label dict out. This separation meant the label contract never leaked into the scoring layer and made the M5 verification test trivial to write — the test just compares strings against the spec verbatim.

**One way implementation diverged from the spec**

The spec described Platt Scaling as "trained on a validation dataset" using a secondary logistic regression fitted to labeled examples. In practice, the calibration parameters (A=6.0, B=−3.0) are hardcoded defaults derived from manual analysis of the signal distribution, not from fitting a model. This was unavoidable — calibrating Platt scaling correctly requires a labeled dataset of human and AI texts with known ground truth, which this project did not include. The hardcoded values produce reasonable output for the test cases but are not statistically guaranteed to generalize. A production deployment would need to fit these parameters on several hundred labeled examples before the calibrated scores could be interpreted as real probabilities.

---

## AI Usage

This project was built iteratively using Claude as a coding assistant. Two specific instances where direction, output, and revision are worth noting:

**Instance 1 — Perplexity signal method**

I asked Claude to implement Signal A using the Groq API with `llama-3.3-70b-versatile` after specifying that as the project's LLM. Claude proposed using the API's `logprobs` parameter to compute token-level log probabilities. When run, this returned a 400 error: `logprobs is not supported with this model`. Claude then proposed an LLM-as-judge fallback — asking the model to rate text predictability on a 0–100 scale. I overrode this because asking an LLM to score its own output predictability is circular and inconsistent across runs. I directed Claude back to its original suggestion (GPT-2 via HuggingFace Transformers), which required adding `transformers` and `torch` to requirements. The final implementation is the original approach Claude suggested before the Groq detour.

**Instance 2 — Calibration diagnosis and weight adjustment**

After running the four calibration inputs, the "Clear AI" text scored `UNCERTAIN` (0.6739) instead of `AI_GENERATED`. I directed Claude to diagnose why. It correctly identified that the n-gram anchoring score (0.0043) was near-zero for a ~60-word text, and that at 40% weight it was actively suppressing the ensemble despite perplexity and burstiness both indicating AI. Claude proposed dynamic weight buckets by text length. I verified the math for both the AI case and the human case before accepting the change, checking that the new weights (0.55/0.30/0.15 for short texts) would push the AI text to ~0.785 without pushing the human text above 0.40. The threshold boundary calculations in the scoring section of this README reflect that manual verification.
