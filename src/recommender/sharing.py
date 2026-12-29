"""Collect ratings from people who agree to share them, to train future models on.

They are stored under a random code that only that person's browser knows. The code
groups one person's ratings, which training needs, and lets them take it all back.
"""

import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime

from recommender.database import connect
from recommender.recommend import Answer

SCHEMA = """
CREATE TABLE IF NOT EXISTS shared_ratings (
    contributor TEXT NOT NULL,
    movie_id    INTEGER NOT NULL,   -- a MovieLens id, or one of ours for a newer movie
    answer      TEXT NOT NULL,      -- liked, ok or disliked
    updated_on  TEXT NOT NULL,
    PRIMARY KEY (contributor, movie_id)
)
"""


def new_contributor() -> str:
    return uuid.uuid4().hex


def is_contributor(text: object) -> bool:
    return isinstance(text, str) and re.fullmatch(r"[0-9a-f]{32}", text) is not None


def share_ratings(contributor: str, answers: Mapping[int, Answer | None]) -> None:
    """Store someone's ratings, replacing what they shared before."""
    today = datetime.now(UTC).date().isoformat()
    rows = [
        (contributor, movie_id, answer.name.lower(), today)
        for movie_id, answer in answers.items()
        if answer is not None
    ]
    with connect() as db:
        db.run(SCHEMA)
        db.run("DELETE FROM shared_ratings WHERE contributor = ?", (contributor,))
        if rows:
            db.run_many("INSERT INTO shared_ratings VALUES (?, ?, ?, ?)", rows)


def take_back(contributor: str) -> None:
    """Delete everything someone has shared."""
    with connect() as db:
        db.run(SCHEMA)
        db.run("DELETE FROM shared_ratings WHERE contributor = ?", (contributor,))
