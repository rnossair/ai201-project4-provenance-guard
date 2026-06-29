# Provenance Guard — Progress Log

## Status

| Milestone | Description | Status |
|---|---|---|
| M3 | Flask skeleton + `/submit` endpoint + Signal A | ✅ Complete |
| M4 | Signal B + confidence scoring + audit log | ✅ Complete |
| M5 | Transparency labels + `/appeal` endpoint + state machine | 🔲 Not started |

---

## Architecture

```
POST /submit
      │
      ├─ compute_signal_a(text)          signals/perplexity_burstiness.py
      │       ├─ compute_perplexity()    GPT-2 forward pass → raw perplexity
      │       └─ compute_burstiness()   sentence-length coefficient of variation
      │
      ├─ compute_signal_b(text)          signals/ngram_anchoring.py
      │       └─ _repetition_ratio()    2/3/4-gram repetition ratio → anchoring_score
      │
      ├─ compute_confidence(a, b)        scoring.py
      │       ├─ normalize each signal via logistic sigmoid
      │       ├─ weighted ensemble (length-adjusted)
      │       ├─ Platt scaling calibration
      │       └─ threshold map → transparency label
      │
      ├─ log_classification(...)         audit.py → audit.db (SQLite, append-only)
      │
      └─ JSON response

GET /log  →  recent audit.db rows as JSON
```

---

## File Structure

```
provenance-guard/
├── app.py                          Flask app + route handlers
├── scoring.py                      Confidence scoring pipeline
├── audit.py                        SQLite audit log (INSERT-only)
├── signals/
│   ├── perplexity_burstiness.py    Signal A: GPT-2 perplexity + burstiness
│   └── ngram_anchoring.py          Signal B: N-gram repetition
├── test_signal_a.py                M3 verification (Signal A extremes)
├── test_scoring.py                 M4 verification (mocked + real text)
├── requirements.txt
└── audit.db                        SQLite audit database (created at runtime)
```

---

## API

### `POST /submit`

**Request:**
```json
{
  "text": "Your text content here.",
  "creator_id": "user-123"
}
```

**Response:**
```json
{
  "content_id": "txt_a3f9c12b",
  "creator_id": "user-123",
  "attribution": "AI_GENERATED",
  "confidence": 0.7843,
  "llm_score": 19.22,
  "status": "classified"
}
```

### `GET /log`

**Response:**
```json
{
  "entries": [
    {
      "id": 3,
      "content_id": "txt_a3f9c12b",
      "creator_id": "user-123",
      "timestamp": "2026-06-29T14:32:10.041Z",
      "attribution": "AI_GENERATED",
      "confidence": 0.7843,
      "llm_score": 19.22,
      "burstiness_cv": 0.2143,
      "anchoring_score": 0.0022,
      "status": "classified"
    }
  ]
}
```

---

## Scoring Pipeline

### Signal A — Statistical Text Properties

**Perplexity** (GPT-2, `transformers`):
- GPT-2 tokenizes the text and computes cross-entropy loss over all tokens
- Converted to perplexity: `exp(loss)`
- Lower = more predictable word choices = stronger AI signal
- Typical range: ~15–30 for AI text, ~40–150+ for human text

**Burstiness** (NLTK):
- Coefficient of variation (`std / mean`) of per-sentence word counts
- Higher = more length variation = stronger human signal
- Typical range: ~0.1–0.3 for AI text, ~0.5–1.0+ for human text

### Signal B — N-Gram Anchoring

- Extracts all 2, 3, and 4-grams from the lowercased, tokenized text
- Computes repetition ratio per n-gram length: `(total − unique) / total`
- Weighted blend: `0.20 × bigram + 0.35 × trigram + 0.45 × fourgram`
- Longer n-grams weighted more — repeating a 4-gram is more diagnostic than a bigram
- Only reliable on texts > ~150 words; weight is reduced for shorter texts

### Confidence Scoring

**Step 1 — Normalize each raw metric to [0, 1]:**
```
P(AI | perplexity) = sigmoid((70  − perplexity)  / 30  )
P(AI | burstiness) = sigmoid((0.4 − burstiness)  / 0.15)
P(AI | anchoring)  = sigmoid((anchoring − 0.3)   / 0.15)
```

**Step 2 — Weighted ensemble (length-adjusted):**

| Text length | Perplexity | Burstiness | Anchoring |
|---|---|---|---|
| < 150 words | 0.55 | 0.30 | 0.15 |
| 150–500 words | 0.45 | 0.20 | 0.35 |
| 500+ words | 0.40 | 0.20 | 0.40 |

Anchoring weight is reduced for short texts because n-gram repetition cannot accumulate meaningfully below ~150 words.

**Step 3 — Platt scaling calibration:**
```
calibrated = sigmoid(6.0 × ensemble − 3.0)
```

**Step 4 — Threshold map (from spec):**

| Calibrated score | Label | UI treatment |
|---|---|---|
| ≥ 0.75 | `AI_GENERATED` | Warning / red-orange |
| 0.40 – 0.74 | `UNCERTAIN` | Informational / amber |
| < 0.40 | `VERIFIED_HUMAN` | Success / green |

---

## Calibration Test Results

4 inputs tested across the confidence range:

| Input | Perplexity | Burstiness | Confidence | Label |
|---|---|---|---|---|
| Clear human (casual ramen review) | 53.40 | 0.611 | 0.3908 | `VERIFIED_HUMAN` |
| Lightly edited AI (remote work) | 57.64 | 0.382 | 0.5116 | `UNCERTAIN` |
| Clear AI (template phrases) | 27.62 | 0.379 | 0.6739 | `UNCERTAIN` |
| Formal academic human | 18.99 | 0.256 | 0.7685 | `AI_GENERATED` ⚠️ |

### Known Limitation — Academic Writing False Positive

Highly structured academic and technical prose produces false positives. GPT-2 assigns low perplexity to formal academic language because such writing is heavily represented in its training corpus. Sentence lengths are also uniform in academic writing, which suppresses burstiness. Both signals misfire simultaneously.

This is an anticipated edge case documented in the project spec. The statistical layer cannot resolve it without additional signals (e.g. discourse coherence, semantic diversity, author metadata). The appeal workflow (M5) provides the human-in-the-loop correction path for this class of false positive.

---

## Audit Log Schema

SQLite table `audit_log` — INSERT only, no UPDATE or DELETE.

| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Auto-increment primary key |
| `content_id` | TEXT | Unique submission identifier (`txt_xxxxxxxx`) |
| `creator_id` | TEXT | Optional submitter identifier |
| `timestamp` | TEXT | ISO 8601 with milliseconds (UTC) |
| `attribution` | TEXT | Transparency label at time of classification |
| `confidence` | REAL | Calibrated score (0.0–1.0) |
| `llm_score` | REAL | Raw GPT-2 perplexity |
| `burstiness_cv` | REAL | Sentence-length coefficient of variation |
| `anchoring_score` | REAL | Weighted n-gram repetition score |
| `status` | TEXT | `classified` / `APPEAL_INGESTION` / `STATE_MUTATION` |

---

## Rate Limiting

Applied to `POST /submit` via Flask-Limiter (keyed by remote IP):

| Window | Limit | Reasoning |
|---|---|---|
| Per minute | 10 requests | Each submission triggers a GPT-2 forward pass (~2–5s of CPU). A human writer submitting, reading, and revising realistically makes 2–3 requests per minute at most — 10 gives 3× headroom while blocking scripted flooding. |
| Per day | 100 requests | Generous for a single user (100 document submissions is a heavy workday). Stops sustained automated scraping without inconveniencing legitimate use. |

Exceeding either limit returns `HTTP 429 Too Many Requests`. Storage backend is in-memory (`memory://`), suitable for single-process local development. A production deployment would switch to Redis (`redis://...`) so limits persist across restarts and scale across workers.

---

## M5 — Remaining Work

- `POST /appeal` endpoint accepting `content_id` and `reason_category`
- State machine: `AI_GENERATED → APPEAL_PENDING → OVERRIDDEN_HUMAN / FLAG_CONFIRMED`
- Transparency label JSON payload (3 tier variants matching spec)
- Appeal events written to `audit_log` via `log_event()` (already stubbed in `audit.py`)
