import sqlite3
from contextlib import closing

from recommender.database import is_configured
from recommender.feedback import MAX_ANSWER_LENGTH, save_feedback


def test_saves_only_given_answers(monkeypatch, tmp_path):
    path = tmp_path / "feedback.db"
    monkeypatch.setenv("FEEDBACK_DATABASE", str(path))
    save_feedback(1, {"heard of it": "Yes", "likely": None, "confusing": "  "})
    save_feedback(2, {"confusing": "'); DROP TABLE feedback; --" + "x" * 1000})
    save_feedback(3, {"confusing": ""})
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute("SELECT response_id, movie_id, question, answer FROM feedback")
        rows = rows.fetchall()
    assert [row[1:3] for row in rows] == [(1, "heard of it"), (2, "confusing")]
    assert rows[0][0] != rows[1][0]
    assert len(rows[1][3]) == MAX_ANSWER_LENGTH


def test_off_unless_configured(monkeypatch):
    monkeypatch.delenv("FEEDBACK_DATABASE", raising=False)
    assert not is_configured()
