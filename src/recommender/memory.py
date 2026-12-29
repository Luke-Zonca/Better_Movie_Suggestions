"""What we remember about a returning visitor, as text their own browser can keep.

It holds only what they told the app directly, never an uploaded Letterboxd export.
We keep no copy unless they also choose to share their ratings (see sharing.py).
"""

import json
from collections.abc import Collection
from dataclasses import dataclass, field

from recommender.recommend import Answer
from recommender.sharing import is_contributor

VERSION = 1
MAX_CHARACTERS = 200_000


@dataclass
class Memory:
    # None means "never suggest this": they turned it down, or already accepted it.
    answers: dict[int, Answer | None] = field(default_factory=dict)
    pending: int | None = None  # a movie they said they would watch
    contributor: str | None = None  # their code, if they share their ratings

    def to_text(self) -> str:
        return json.dumps(
            {
                "version": VERSION,
                "answers": self.answers,
                "pending": self.pending,
                "contributor": self.contributor,
            }
        )

    @classmethod
    def from_text(cls, text: str, known: Collection[int]) -> "Memory | None":
        """Read saved text, or return None if there is nothing usable.

        Visitors can edit what their browser stores, so nothing in it is trusted.
        """
        if not text or len(text) > MAX_CHARACTERS:
            return None
        try:
            data = json.loads(text)
            if data["version"] != VERSION:
                return None
            answers = {
                int(movie_id): None if answer is None else Answer(answer)
                for movie_id, answer in data["answers"].items()
                if int(movie_id) in known
            }
            pending = data["pending"]
            contributor = data.get("contributor")
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return None
        is_known = type(pending) is int and pending in known
        return cls(
            answers,
            pending if is_known else None,
            contributor if is_contributor(contributor) else None,
        )
