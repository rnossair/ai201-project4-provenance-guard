## Detection Signal:

### **Signal A:** Statistical Text Properties (Perplexity & Burstiness)
- Perplexity (Predictability): Measures how "surprised" a language model is by a text. AI writing typically has low perplexity because it sticks to high-probability word choices.

- Burstiness (Variation): Human writing features "bursts" of creativity—a mix of long, complex sentences followed by short, punchy ones. AI text tends to be incredibly uniform in sentence length and structure.

### **Signal B:** Semantic and Syntactic Repetition (N-Gram Anchoring)

- **N-gram Frequency:** Analyze the frequency of 2-gram, 3-gram, and 4-gram combinations. AI text often over-indexes on specific phrase structures compared to natural human corpora.

## Uncertainty Reasoning

What does a confidence score of 0.6 mean to your system? How will you map raw signal outputs to a calibrated score? What threshold separates "likely AI" from "uncertain" from "likely human"?

### Raw vs Calibrated Score
- Raw Score (0.6): This simply means that across features (perplexity, n-grams, etc.), the mathematical distance slightly favors an AI classification. However, a raw 0.6 has an incredibly high rate of false positives—frequently capturing non-native English speakers, highly structured academic writing, or heavily edited human text.

- Calibrated Score (0.6 / 60%): If our system is properly calibrated using Platt Scaling or Isotonic Regression, a score of 0.6 carries a specific statistical promise: “Out of 100 samples given a score of 0.6, exactly 60 of them are actually AI-generated, and 40 are human.”

### Mapping raw scores to calibrated scores

Raw signals (like a perplexity value of 24.5 or an n-gram repetition index of 0.12) cannot be dumped straight into a user-facing percentage. They must pass through a calibration pipeline.
Step 1: Convert raw metrics into bounded local probabilities. For example, pass a raw perplexity metric x through a logistic sigmoid function to bound it between 0 and 1.
Step 2: Combine the normalized signals into a single raw ensemble score.
Step 3: To ensure the weighted ensemble matches real-world frequencies, pass it through a post-processing calibration layer trained on a validation dataset. Platt Scaling applies a secondary logistic regression to the output:

## Transparency Label Design

### Variant 1: High-Confidence AI
* **Condition:** Calibrated Probability >= 75%
* **Label:** `AI_GENERATED`
* **UI Presentation:** Warning / Alert (e.g., Red/Orange Accent)

**AI-Generated Content**
_High-certainty match for automated writing patterns and uniform structure._

---

### Variant 2: High-Confidence Human
* **Condition:** Calibrated Probability < 40%
* **Label:** `VERIFIED_HUMAN`
* **UI Presentation:** Success / Neutral (e.g., Green/Gray Accent)

**Verified Human**
_Highly dynamic text structure characteristic of human variation._

---

### Variant 3: Uncertain / Mixed
* **Condition:** Calibrated Probability 40% to 75% (e.g., 0.6 score)
* **Label:** `UNCERTAIN`
* **UI Presentation:** Informational / Pending (e.g., Amber/Yellow Accent)

**Unverified Copy**
_Inconclusive patterns detected. This text displays a mix of human-like variation and automated editing structures._

## Appeals Workflow 

**Authorized Actor:** Content Owner

### Appeal Data Submission Ingestion (JSON Payload)
```json
{
  "appeal_id": "apl_771092_x",
  "content_id": "txt_98234710",
  "account_id": "acc_beta_user_88",
  "timestamp": "2026-06-27T14:55:00Z",
  "submission_context": {
    "reason_category": "AI_ASSISTED_HUMAN_DIRECTED",
    "user_justification": "Text was originally drafted by hand. Grammarly was used exclusively for localized syntax optimization and structural proofreading.",
    "domain_tags": ["academic_essay", "legal_brief"]
  }
}
```

### Database State Transitions
The system routes the document's visibility matrix using an explicit tracking enum string

```text
                  ┌─────────────────┐
                  │  AI_GENERATED   │ (Original Backend Output)
                  └────────┬────────┘
                           │
                 [ Action: Submit Appeal ]
                           │
                           ▼
                  ┌─────────────────┐
                  │ APPEAL_PENDING  │ (Frontend Label: "Under Review")
                  └────────┬────────┘
                           │
         ┌─────────────────┴─────────────────┐
         ▼                                   ▼
 [ Action: Approve ]                 [ Action: Reject ]
         │                                   │
         ▼                                   ▼
┌─────────────────┐                 ┌─────────────────┐
│ OVERRIDDEN_HUMAN│                 │  FLAG_CONFIRMED │
└─────────────────┘                 └─────────────────┘
(Label Suppressed)                  (Label Locked Permanent)
```

### Immutable System Audit Log Format
Appeals activity writes to an append-only, immutable security log file. Original statistical detector telemetry is preserved to prevent data poisoning.

```text
[2026-06-27T14:52:00Z] EVENT: CLASSIFICATION_RUN | CONTENT_ID: txt_98234710 | RAW_SCORE: 0.88 | STATUS: FLAGGED
[2026-06-27T14:55:00Z] EVENT: APPEAL_INGESTION    | APPEAL_ID: apl_771092_x  | USER_ID: usr_3310   | TARGET: txt_98234710
[2026-06-27T14:55:01Z] EVENT: STATE_MUTATION      | TARGET_ID: txt_98234710  | FROM: FLAGGED       | TO: APPEAL_PENDING
```

---

### Human Reviewer Administrative Queue Interface

When a moderation agent pulls an active tracking ticket from the pending workload pool, the dashboard provides a specialized diagnostic control block:

### Layout Core Components

* **Metadata Header Panel**
  * Ticket Reference String & Submission Timestamp.
  * Submitter Profile Vector: Account creation date, total historical text runs, and lifetime appeal approval rate.

* **Dual Pane Context Viewer**
  * **Left Side Matrix:** Native text canvas. Tokens identified by the system as "Highly Predictable / Fixed Choice" are highlighted using yellow background markers to trace repeating syntactic anchors.
  * **Right Side Matrix:** User-submitted context. Displays the selected `reason_category` value alongside the raw input explanation text.

* **Statistical Diagnostics Console**
  * Real-time metrics visualization showing the global sentence length variance curve (Burstiness Matrix) alongside the global running log-likelihood ratio (Perplexity Curve).

### Operational Action Block
The internal user must execute one of three explicit button actions to clear the open system ticket:

1. **`[APPROVE_APPEAL]`**
   * Sets content index state to `OVERRIDDEN_HUMAN`.
   * Clears visibility badges across public-facing downstream UI nodes.
2. **`[REJECT_APPEAL]`**
   * Sets content index state to `FLAG_CONFIRMED`.
   * Freezes future appeal access routes for this specific content reference token.
3. **`[ESCALATE_TICKET]`**
   * Reroutes the processing ticket into the Senior Engineering / Risk verification workpool for forensic data analysis.


## Anticipated Edge Cases

- Non-native English Speaker Content (False Positives)

- Heavily Templated Technical Documentation (technical writing, system manuals, or standard operating procedures (SOPs))

## Architecture 

### 1) Submission Flow

POST /submit => Perplexity & Anchoring => N-Gram Anchoring => confidence scoring => transparency label => audit log => response

### 2) Appeal flow

POST /appeal → status update → audit log → response

---

## AI Tool Plan

### M3: Submission Endpoint + First Signal
* **Spec Sections to Provide:** * Section 1: Core Detection Signals (Focus on Signal A: Statistical Text Properties).
  * The Architecture Diagram (1. Content Submission Flow).
* **What to Ask For:** * A basic backend app skeleton (e.g., Flask or Express).
  * The `/submit` POST endpoint route handler.
  * The logic function for the first signal (Perplexity/Burstiness calculation), including tokenization setup.
* **How to Verify:** * Write a quick test script to pass known extremes directly into the signal function before wiring it to the endpoint. Feed it a raw ChatGPT response and a handwritten personal email. 
  * Assert that the raw statistical scores are quantifiably different.

### M4: Second Signal + Confidence Scoring
* **Spec Sections to Provide:** * Section 1: Core Detection Signals (Focus on Signal B: N-Gram Anchoring).
  * Section 2: Confidence Scoring Architecture (Mapping Raw Signals to Calibrated Score & Threshold Tiers).
  * The Architecture Diagram.
* **What to Ask For:** * The logic function for the second signal (N-Gram / Lexical Repetition).
  * The weighted ensemble formula to combine both raw signals.
  * The probability calibration logic to convert the raw ensemble output into a 0.0 - 1.0 confidence score.
* **How to Verify:** * Run a batch of sample texts through the combined scoring layer. 
  * Check that the final calibrated scores vary meaningfully: highly structural text should confidently hit > 0.85, dynamic text should drop < 0.50, and you should be able to land a text in the 0.40–0.75 "Uncertain" band by mixing the two.

### M5: Production Layer (Labels & Appeals)
* **Spec Sections to Provide:** * Section 3: Content Transparency Label Specification (The three variants).
  * Appeals Workflow Architecture Specification (State Machine & JSON payloads).
  * The Architecture Diagram (2. User Appeal Flow).
* **What to Ask For:** * The conditional logic mapping the final calibrated score to the exact JSON response payload containing the transparency label text and tier.
  * The `/appeal` POST endpoint.
  * The state mutation logic to update the database status (e.g., `AI_GENERATED` to `APPEAL_PENDING`) and trigger the mock audit log write.
* **How to Verify:** * Mock the scoring layer to artificially force all three possible label outcomes and verify the JSON payload matches the specification perfectly.
* Send a mock POST request to `/appeal` with a specific `content_id` and assert that the item's state correctly shifts to `APPEAL_PENDING`.
