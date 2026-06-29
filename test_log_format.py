"""
Verifies the audit log captures every required field and is structured JSON.

Required fields per spec:
  - timestamp
  - content_id
  - attribution  (attribution result)
  - confidence   (confidence score)
  - llm_score    (Signal A: perplexity)
  - burstiness_cv (Signal A: burstiness)
  - anchoring_score (Signal B: n-gram anchoring)
  - has_appeal   (whether an appeal has been filed)

Seeds data directly — no GPT-2 startup required.
"""
import json
import app as flask_app
from audit import (
    create_content_record,
    create_appeal_record,
    log_classification,
    get_log,
)

REQUIRED_FIELDS = [
    "timestamp",
    "content_id",
    "attribution",
    "confidence",
    "llm_score",
    "burstiness_cv",
    "anchoring_score",
    "has_appeal",
]

# ── Seed: one classification without an appeal ──────────────────────────────
log_classification(
    content_id="txt_logtest01",
    creator_id="test-user",
    attribution="VERIFIED_HUMAN",
    confidence=0.31,
    llm_score=88.4,
    burstiness_cv=0.72,
    anchoring_score=0.004,
    status="classified",
)
create_content_record(
    content_id="txt_logtest01",
    attribution="VERIFIED_HUMAN",
    confidence=0.31,
)

# ── Seed: one classification with an appeal ──────────────────────────────────
log_classification(
    content_id="txt_logtest02",
    creator_id="test-user",
    attribution="AI_GENERATED",
    confidence=0.83,
    llm_score=21.1,
    burstiness_cv=0.18,
    anchoring_score=0.031,
    status="classified",
)
create_content_record(
    content_id="txt_logtest02",
    attribution="AI_GENERATED",
    confidence=0.83,
)
create_appeal_record(
    appeal_id="apl_logtest01",
    content_id="txt_logtest02",
    account_id="test-user",
    reason_category="AI_ASSISTED_HUMAN_DIRECTED",
    user_justification="Written by hand, lightly edited.",
    domain_tags=["academic_essay"],
)

# ── Pull log and verify ───────────────────────────────────────────────────────
entries = get_log()
seeded = [e for e in entries if e["content_id"] in ("txt_logtest01", "txt_logtest02")]

print(f"Total log entries returned : {len(entries)}")
print(f"Seeded entries found       : {len(seeded)}\n")
print("── Sample log output (JSON) ──")
print(json.dumps(seeded, indent=2))
print()

# ── Field-by-field assertions ─────────────────────────────────────────────────
print("── Field verification ──")
for entry in seeded:
    cid = entry["content_id"]
    for field in REQUIRED_FIELDS:
        assert field in entry, f"FAIL [{cid}]: missing field '{field}'"
        assert entry[field] is not None, f"FAIL [{cid}]: field '{field}' is None"
        print(f"  [{cid}] {field}: {entry[field]!r}  ✓")
    print()

# ── Appeal flag correctness ───────────────────────────────────────────────────
no_appeal  = next(e for e in seeded if e["content_id"] == "txt_logtest01")
has_appeal = next(e for e in seeded if e["content_id"] == "txt_logtest02")

assert no_appeal["has_appeal"] == 0,  "FAIL: txt_logtest01 should have has_appeal=0"
assert has_appeal["has_appeal"] == 1, "FAIL: txt_logtest02 should have has_appeal=1"
print("has_appeal flag: 0 for no appeal, 1 for appealed  ✓\n")

# ── Confirm GET /log returns the same structured JSON via the endpoint ────────
client = flask_app.app.test_client()
resp = client.get("/log")
assert resp.status_code == 200
body = resp.get_json()
assert "entries" in body
assert isinstance(body["entries"], list)
sample = body["entries"][0]
for field in REQUIRED_FIELDS:
    assert field in sample, f"FAIL: GET /log response missing field '{field}'"
print("GET /log endpoint returns structured JSON with all required fields  ✓")
print("\nAll checks PASSED.")
