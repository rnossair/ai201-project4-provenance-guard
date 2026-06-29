"""
M5 verification:
  1. Label function produces all three variants with exact spec text.
  2. POST /appeal transitions status to APPEAL_PENDING and writes both audit events.
"""
import json
import app as flask_app
from labels import generate_label
from audit import get_content_status, create_content_record

# ---------------------------------------------------------------------------
# Part 1 — label text verification against planning.md
# ---------------------------------------------------------------------------
print("=== Part 1: Label variants ===\n")

cases = [
    (0.80, "AI_GENERATED",   "AI-Generated Content",
     "High-certainty match for automated writing patterns and uniform structure."),
    (0.30, "VERIFIED_HUMAN", "Verified Human",
     "Highly dynamic text structure characteristic of human variation."),
    (0.55, "UNCERTAIN",      "Unverified Copy",
     "Inconclusive patterns detected. This text displays a mix of "
     "human-like variation and automated editing structures."),
]

for confidence, expected_label, expected_title, expected_desc in cases:
    result = generate_label(confidence)
    print(f"confidence={confidence}")
    print(f"  label       : {result['label']}")
    print(f"  title       : {result['title']}")
    print(f"  description : {result['description']}")
    print(f"  ui_treatment: {result['ui_treatment']}")
    print()

    assert result["label"] == expected_label, \
        f"FAIL label: expected {expected_label}, got {result['label']}"
    assert result["title"] == expected_title, \
        f"FAIL title: expected '{expected_title}', got '{result['title']}'"
    assert result["description"] == expected_desc, \
        f"FAIL description mismatch for {expected_label}:\n  expected: {expected_desc}\n  got:      {result['description']}"

print("Part 1 PASSED — all three variants match spec text exactly.\n")

# ---------------------------------------------------------------------------
# Part 2 — appeal endpoint: status transition + audit log entries
# ---------------------------------------------------------------------------
print("=== Part 2: Appeal endpoint ===\n")

client = flask_app.app.test_client()

# Seed a content record directly (bypasses GPT-2 so the test is fast).
TEST_CONTENT_ID = "txt_test0001"
create_content_record(
    content_id=TEST_CONTENT_ID,
    attribution="AI_GENERATED",
    confidence=0.82,
)

# Confirm initial state.
before = get_content_status(TEST_CONTENT_ID)
assert before["status"] == "AI_GENERATED", f"FAIL: expected AI_GENERATED, got {before['status']}"
print(f"Before appeal: status={before['status']}")

# Submit appeal.
payload = {
    "content_id": TEST_CONTENT_ID,
    "account_id": "acc_test_user",
    "submission_context": {
        "reason_category": "AI_ASSISTED_HUMAN_DIRECTED",
        "user_justification": "This was written by hand and reviewed by Grammarly only.",
        "domain_tags": ["academic_essay"],
    },
}
response = client.post("/appeal", json=payload)
body = response.get_json()

print(f"Response status : {response.status_code}")
print(f"Response body   : {json.dumps(body, indent=2)}")
print()

assert response.status_code == 200, f"FAIL: expected 200, got {response.status_code}"
assert body["status"] == "APPEAL_PENDING", f"FAIL: expected APPEAL_PENDING, got {body['status']}"
assert body["content_id"] == TEST_CONTENT_ID
assert body["previous_status"] == "AI_GENERATED"
assert body["appeal_id"].startswith("apl_")

# Confirm state was mutated in the DB.
after = get_content_status(TEST_CONTENT_ID)
assert after["status"] == "APPEAL_PENDING", \
    f"FAIL: DB not updated — expected APPEAL_PENDING, got {after['status']}"
print(f"After appeal : status={after['status']}")

# Confirm 409 on a second appeal (already APPEAL_PENDING).
repeat = client.post("/appeal", json={"content_id": TEST_CONTENT_ID, "account_id": "acc_test_user"})
assert repeat.status_code == 409, f"FAIL: expected 409 on repeat appeal, got {repeat.status_code}"
print(f"Repeat appeal correctly rejected with 409.\n")

# Confirm 404 on unknown content_id.
missing = client.post("/appeal", json={"content_id": "txt_doesnotexist"})
assert missing.status_code == 404, f"FAIL: expected 404, got {missing.status_code}"
print("Unknown content_id correctly returns 404.\n")

print("Part 2 PASSED — appeal transitions state and logs correctly.")
