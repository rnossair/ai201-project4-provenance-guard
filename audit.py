import json
import os
import sqlite3
from datetime import datetime, timezone

_DB_PATH = os.path.join(os.path.dirname(__file__), "audit.db")


def _init_db() -> None:
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                content_id      TEXT    NOT NULL,
                creator_id      TEXT,
                timestamp       TEXT    NOT NULL,
                attribution     TEXT,
                confidence      REAL,
                llm_score       REAL,
                burstiness_cv   REAL,
                anchoring_score REAL,
                status          TEXT    NOT NULL,
                extra_data      TEXT
            )
        """)

        # Mutable state index — one row per content_id, updated on each transition.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS content_status (
                content_id   TEXT PRIMARY KEY,
                status       TEXT NOT NULL,
                attribution  TEXT,
                confidence   REAL,
                created_at   TEXT NOT NULL,
                updated_at   TEXT NOT NULL
            )
        """)

        # Appeal records — one row per submitted appeal.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS appeals (
                appeal_id          TEXT PRIMARY KEY,
                content_id         TEXT NOT NULL,
                account_id         TEXT,
                reason_category    TEXT,
                user_justification TEXT,
                domain_tags        TEXT,
                submitted_at       TEXT NOT NULL
            )
        """)

        # Migrations for existing databases.
        for migration in [
            "ALTER TABLE audit_log ADD COLUMN anchoring_score REAL",
            "ALTER TABLE audit_log ADD COLUMN extra_data TEXT",
        ]:
            try:
                conn.execute(migration)
            except sqlite3.OperationalError:
                pass

        conn.commit()


_init_db()


def _now_iso() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def log_classification(
    *,
    content_id: str,
    creator_id: str | None,
    attribution: str | None,
    confidence: float | None,
    llm_score: float | None,
    burstiness_cv: float | None,
    anchoring_score: float | None = None,
    status: str,
) -> None:
    """
    Appends one classification record to the audit log.
    This table is INSERT-only — no UPDATE or DELETE is ever issued against it.
    """
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO audit_log
                (content_id, creator_id, timestamp, attribution,
                 confidence, llm_score, burstiness_cv, anchoring_score, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content_id,
                creator_id,
                _now_iso(),
                attribution,
                confidence,
                llm_score,
                burstiness_cv,
                anchoring_score,
                status,
            ),
        )
        conn.commit()


def get_log(limit: int = 50) -> list[dict]:
    """
    Returns the most recent classification entries, newest first.
    Each row includes a has_appeal flag derived from the appeals table
    so callers don't have to cross-reference event rows manually.
    """
    with sqlite3.connect(_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                a.id,
                a.content_id,
                a.creator_id,
                a.timestamp,
                a.attribution,
                a.confidence,
                a.llm_score,
                a.burstiness_cv,
                a.anchoring_score,
                a.status,
                CASE WHEN ap.appeal_id IS NOT NULL THEN 1 ELSE 0 END AS has_appeal
            FROM audit_log a
            LEFT JOIN appeals ap ON a.content_id = ap.content_id
            WHERE a.status = 'classified'
            ORDER BY a.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def log_event(*, content_id: str, event: str, **extra) -> None:
    """
    Appends a state-transition event to audit_log.
    extra kwargs are serialized into the extra_data JSON column.
    """
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO audit_log
                (content_id, creator_id, timestamp, attribution,
                 confidence, llm_score, burstiness_cv, anchoring_score, status, extra_data)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content_id,
                extra.get("account_id"),
                _now_iso(),
                None,
                None,
                None,
                None,
                None,
                event,
                json.dumps(extra) if extra else None,
            ),
        )
        conn.commit()


def create_content_record(
    *, content_id: str, attribution: str, confidence: float
) -> None:
    """Inserts the initial content state row after a successful classification."""
    now = _now_iso()
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO content_status
                (content_id, status, attribution, confidence, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (content_id, attribution, attribution, confidence, now, now),
        )
        conn.commit()


def get_content_status(content_id: str) -> dict | None:
    """Returns the current state of a content item, or None if not found."""
    with sqlite3.connect(_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM content_status WHERE content_id = ?", (content_id,)
        ).fetchone()
    return dict(row) if row else None


def update_content_status(content_id: str, new_status: str) -> None:
    """Mutates the current state of a content item."""
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute(
            "UPDATE content_status SET status = ?, updated_at = ? WHERE content_id = ?",
            (new_status, _now_iso(), content_id),
        )
        conn.commit()


def create_appeal_record(
    *,
    appeal_id: str,
    content_id: str,
    account_id: str | None,
    reason_category: str | None,
    user_justification: str | None,
    domain_tags: list | None,
) -> None:
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO appeals
                (appeal_id, content_id, account_id, reason_category,
                 user_justification, domain_tags, submitted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                appeal_id,
                content_id,
                account_id,
                reason_category,
                user_justification,
                json.dumps(domain_tags) if domain_tags else None,
                _now_iso(),
            ),
        )
        conn.commit()
