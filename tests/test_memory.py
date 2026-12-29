import json

import pytest

from recommender.memory import Memory
from recommender.recommend import Answer

KNOWN = {1, 2, 3}


def test_round_trip():
    memory = Memory({1: Answer.LIKED, 2: Answer.DISLIKED, 3: None}, pending=3, contributor="ab" * 16)
    assert Memory.from_text(memory.to_text(), KNOWN) == memory


@pytest.mark.parametrize(
    "text",
    [
        "", "not json", "[]", "null", "{}", '{"version": 99, "answers": {}, "pending": null}',
        '{"version": 1, "answers": [], "pending": null}',
        '{"version": 1, "answers": {"1": 7}, "pending": null}',
        '{"version": 1, "answers": {"x": 1}, "pending": null}',
        "[" * 100_000,
        "x" * 300_000,
    ],
)  # fmt: skip
def test_unusable_text_is_ignored(text):
    assert Memory.from_text(text, KNOWN) is None


def test_unknown_movies_are_dropped():
    text = json.dumps({"version": 1, "answers": {"1": 1, "99": 1}, "pending": [99]})
    assert Memory.from_text(text, KNOWN) == Memory({1: Answer.LIKED})


def test_made_up_code_is_dropped():
    text = Memory({1: Answer.LIKED}, contributor="'; DROP TABLE x").to_text()
    assert Memory.from_text(text, KNOWN).contributor is None
