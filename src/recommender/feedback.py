"""Save questionnaire answers, without anything that says who gave them."""

import uuid
from collections.abc import Mapping
from datetime import UTC, datetime

from recommender.database import connect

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


def save_feedback(movie_id: int, answers: Mapping[str, object]) -> None:
    """Store the answers that were given, skipping blank ones."""
    response_id = uuid.uuid4().hex
    now = datetime.now(UTC).isoformat(timespec="seconds")
    rows = [
        (response_id, now, movie_id, question, str(answer).strip()[:MAX_ANSWER_LENGTH])
        for question, answer in answers.items()
        if answer is not None and str(answer).strip()
    ]
    if rows:
        with connect() as db:
            db.run(SCHEMA)
            db.run_many("INSERT INTO feedback VALUES (?, ?, ?, ?, ?)", rows)
