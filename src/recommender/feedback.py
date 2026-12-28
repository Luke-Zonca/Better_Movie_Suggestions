"""Save questionnaire answers, without anything that says who gave them.

FEEDBACK_DATABASE says where: a postgresql:// address on the live site, or the path of
a SQLite file on your own computer. Without it the app shows no questionnaire, because
the free hosting wipes its disk and the answers would be lost.
"""

import os
import sqlite3
import uuid
from collections.abc import Mapping
from contextlib import closing
from datetime import UTC, datetime

DATABASE_SETTING = "FEEDBACK_DATABASE"
MAX_ANSWER_LENGTH = 500

# One row per answer, so questions can change without changing the table.
SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    response_id  TEXT NOT NULL,   -- groups the answers sent together
    submitted_at TEXT NOT NULL,
    movie_id     INTEGER NOT NULL,
    question     TEXT NOT NULL,
    answer       TEXT NOT NULL,
    PRIMARY KEY (response_id, question)
)
"""


def is_configured() -> bool:
    return bool(os.environ.get(DATABASE_SETTING))


def save_feedback(movie_id: int, answers: Mapping[str, object]) -> None:
    """Store the answers that were given, skipping blank ones."""
    response_id = uuid.uuid4().hex
    now = datetime.now(UTC).isoformat(timespec="seconds")
    rows = [
        (response_id, now, movie_id, question, str(answer).strip()[:MAX_ANSWER_LENGTH])
        for question, answer in answers.items()
        if answer is not None and str(answer).strip()
    ]
    if not rows:
        return
    address = os.environ[DATABASE_SETTING]
    if address.startswith(("postgresql://", "postgres://")):
        import psycopg  # only the live site needs it

        # Hosted databases share connections, which prepared statements do not survive.
        connection = psycopg.connect(address, connect_timeout=10, prepare_threshold=None)
        mark = "%s"
    else:
        connection, mark = sqlite3.connect(address), "?"
    marks = ", ".join([mark] * len(rows[0]))
    with closing(connection) as conn:
        cursor = conn.cursor()
        cursor.execute(SCHEMA)
        cursor.executemany(f"INSERT INTO feedback VALUES ({marks})", rows)
        conn.commit()
