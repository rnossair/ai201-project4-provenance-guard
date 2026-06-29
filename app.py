import logging
import uuid

from flask import Flask, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from audit import (
    create_appeal_record,
    create_content_record,
    get_content_status,
    get_log,
    log_classification,
    log_event,
    update_content_status,
)
from labels import generate_label
from scoring import compute_confidence
from signals.ngram_anchoring import compute_signal_b
from signals.perplexity_burstiness import compute_signal_a

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)


@app.route("/submit", methods=["POST"])
@limiter.limit("10 per minute; 100 per day")
def submit():
    data = request.get_json(silent=True)

    if not data or "text" not in data:
        return jsonify({"error": "Request body must include a 'text' field."}), 400

    text = data["text"].strip()
    if not text:
        return jsonify({"error": "'text' field cannot be empty."}), 400

    creator_id = data.get("creator_id")
    content_id = f"txt_{uuid.uuid4().hex[:8]}"
    logger.info("SUBMIT | content_id=%s | creator_id=%s | chars=%d", content_id, creator_id, len(text))

    signal_a = compute_signal_a(text)
    signal_b = compute_signal_b(text)
    scoring  = compute_confidence(signal_a, signal_b)

    label = generate_label(scoring["confidence"])

    log_classification(
        content_id=content_id,
        creator_id=creator_id,
        attribution=scoring["attribution"],
        confidence=scoring["confidence"],
        llm_score=signal_a["perplexity"],
        burstiness_cv=signal_a["burstiness_cv"],
        anchoring_score=signal_b["anchoring_score"],
        status="classified",
    )
    create_content_record(
        content_id=content_id,
        attribution=scoring["attribution"],
        confidence=scoring["confidence"],
    )

    return jsonify({
        "content_id":  content_id,
        "creator_id":  creator_id,
        "confidence":  scoring["confidence"],
        "label":       label,
        "status":      "classified",
    })


@app.route("/appeal", methods=["POST"])
def appeal():
    data = request.get_json(silent=True)

    if not data or "content_id" not in data:
        return jsonify({"error": "Request body must include 'content_id'."}), 400

    content_id = data["content_id"]
    account_id = data.get("account_id")
    ctx = data.get("submission_context", {})

    record = get_content_status(content_id)
    if record is None:
        return jsonify({"error": f"content_id '{content_id}' not found."}), 404

    appealable = {"AI_GENERATED", "UNCERTAIN"}
    if record["status"] not in appealable:
        return jsonify({
            "error": f"Content status '{record['status']}' is not eligible for appeal.",
            "current_status": record["status"],
        }), 409

    appeal_id = f"apl_{uuid.uuid4().hex[:8]}"
    from_status = record["status"]

    create_appeal_record(
        appeal_id=appeal_id,
        content_id=content_id,
        account_id=account_id,
        reason_category=ctx.get("reason_category"),
        user_justification=ctx.get("user_justification"),
        domain_tags=ctx.get("domain_tags"),
    )

    log_event(
        content_id=content_id,
        event="APPEAL_INGESTION",
        appeal_id=appeal_id,
        account_id=account_id,
        reason_category=ctx.get("reason_category"),
    )

    update_content_status(content_id, "APPEAL_PENDING")

    log_event(
        content_id=content_id,
        event="STATE_MUTATION",
        from_status=from_status,
        to_status="APPEAL_PENDING",
        appeal_id=appeal_id,
    )

    logger.info(
        "APPEAL | appeal_id=%s | content_id=%s | %s → APPEAL_PENDING",
        appeal_id, content_id, from_status,
    )

    return jsonify({
        "appeal_id":      appeal_id,
        "content_id":     content_id,
        "status":         "APPEAL_PENDING",
        "previous_status": from_status,
        "message":        "Your appeal has been submitted and is under review.",
    })


@app.route("/log", methods=["GET"])
def log():
    return jsonify({"entries": get_log()})


if __name__ == "__main__":
    app.run(debug=True)
