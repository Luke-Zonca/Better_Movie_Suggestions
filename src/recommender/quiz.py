"""The quiz: ask about a few movies, then recommend one.

`QuizSession` holds all the logic and does no input or output, so the command
line below and the Streamlit app (phase 4) can share it.

Usage:
    python -m recommender.quiz
"""

import argparse
import sqlite3
from collections.abc import Collection
from contextlib import closing
from pathlib import Path

import numpy as np

from recommender.load_data import DEFAULT_DB_PATH
from recommender.recommend import Recommendation, Recommender
from recommender.similarity import DEFAULT_MODEL_PATH, ItemModel

ANSWERS_NEEDED = 3
MAX_QUESTIONS = 10

# Skip a question this similar to one already asked: its answer is predictable.
MAX_SIMILARITY = 0.15
# Pick at random among this many of the best questions, so sessions vary.
TOP_QUESTIONS = 5


class QuestionPicker:
    """Chooses movies that are likely to be seen and that split opinion."""

    def __init__(self, conn: sqlite3.Connection, recommender: Recommender) -> None:
        self.recommender = recommender
        movie_ids = recommender.model.movie_ids
        self._value = np.zeros(len(movie_ids))

        # A question is only useful if the user has seen the movie AND we could not
        # have guessed the answer. So its value is
        #   (share of users who rated it) * (variance of its ratings).
        # The share's denominator is the same for every movie, so it is left out.
        rows = conn.execute(
            "SELECT movie_id, COUNT(*), "
            "       AVG(rating * rating) - AVG(rating) * AVG(rating) "
            "FROM ratings GROUP BY movie_id"
        )
        for movie_id, num_ratings, variance in rows:
            for position in recommender.positions([movie_id]):
                self._value[position] = num_ratings * variance

    def pick(
        self,
        rng: np.random.Generator,
        genre: str | None = None,
        asked: Collection[int] = (),
        only: Collection[int] | None = None,
    ) -> int | None:
        """Return a movie to ask about next, or None if there are none left.

        `only` limits the choice to certain movies. The evaluation uses it to ask
        simulated users about movies they have rated.
        """
        model = self.recommender.model
        available = self.recommender.in_genre(genre).copy()
        if only is not None:
            is_included = np.zeros_like(available)
            is_included[self.recommender.positions(only)] = True
            available &= is_included

        asked_positions = self.recommender.positions(asked)
        available[asked_positions] = False
        if asked_positions:
            closest = model.neighbors[asked_positions].toarray().max(axis=0)
            distinct = available & (closest <= MAX_SIMILARITY)
            if distinct.any():  # otherwise a similar question beats none at all
                available = distinct

        choices = np.flatnonzero(available)
        if len(choices) == 0:
            return None
        best = choices[np.argsort(-self._value[choices], kind="stable")][:TOP_QUESTIONS]
        return int(model.movie_ids[rng.choice(best)])


class QuizSession:
    """One user's session. Call next_question/answer until done, then recommend."""

    def __init__(
        self,
        recommender: Recommender,
        picker: QuestionPicker,
        genre: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.recommender = recommender
        self.picker = picker
        self.genre = genre
        self.rng = rng if rng is not None else np.random.default_rng()
        self.profile: dict[int, bool] = {}  # movie id -> liked?
        self.shown: set[int] = set()  # questions and recommendations
        self.num_questions = 0

    @property
    def quiz_finished(self) -> bool:
        has_enough = len(self.profile) >= ANSWERS_NEEDED and any(self.profile.values())
        return has_enough or self.num_questions >= MAX_QUESTIONS

    def next_question(self) -> int | None:
        """Return the next movie to ask about, or None when the quiz is over."""
        if self.quiz_finished:
            return None
        movie_id = self.picker.pick(self.rng, self.genre, asked=self.shown)
        if movie_id is not None:
            self.shown.add(movie_id)
            self.num_questions += 1
        return movie_id

    def answer(self, movie_id: int, liked: bool | None) -> None:
        """Record an answer. None means "haven't seen", which tells us nothing."""
        if movie_id not in self.shown:
            raise ValueError(f"movie {movie_id} has not been shown")
        if liked is not None:
            self.profile[movie_id] = liked

    def recommend(self) -> Recommendation | None:
        """Return one movie not shown before, or None if the genre has run out."""
        picks = self.recommender.recommend(self.profile, self.genre, exclude=self.shown)
        if not picks:
            return None
        self.shown.add(picks[0].movie_id)
        return picks[0]


def load_titles(conn: sqlite3.Connection) -> dict[int, str]:
    """Return "Title (year)" for every movie."""
    return {
        movie_id: f"{title} ({year})" if year else title
        for movie_id, title, year in conn.execute("SELECT movie_id, title, year FROM movies")
    }


def ask(prompt: str, choices: dict[str, bool | None]) -> bool | None:
    """Ask until the user types one of the choices."""
    while True:
        reply = input(prompt).strip().lower()
        if reply in choices:
            return choices[reply]
        print(f"  Please type one of: {', '.join(choices)}")


def ask_genre(genres: list[str]) -> str | None:
    """Ask for a genre by name or number. Enter means "anything"."""
    print("Genres:")
    for number, genre in enumerate(genres, start=1):
        print(f"  {number:>2}. {genre}")
    by_reply = {genre.lower(): genre for genre in genres}
    by_reply |= {str(number): genre for number, genre in enumerate(genres, start=1)}
    while True:
        reply = input("Pick a genre (name or number, Enter for anything): ")
        reply = reply.strip().lower()
        if reply in ("", "anything"):
            return None
        if reply in by_reply:
            return by_reply[reply]
        print("  That is not in the list.")


def play(session: QuizSession, titles: dict[int, str]) -> None:
    """Run one session on the command line."""
    print("\nHave you seen these? y = liked, n = didn't like, s = haven't seen\n")
    while (movie_id := session.next_question()) is not None:
        liked = ask(f"  {titles[movie_id]} [y/n/s]: ", {"y": True, "n": False, "s": None})
        session.answer(movie_id, liked)

    while (pick := session.recommend()) is not None:
        print(f"\nWatch this: {titles[pick.movie_id]}")
        if pick.because_of:
            reasons = " and ".join(titles[id_] for id_ in pick.because_of)
            print(f"  because you liked {reasons}")
        else:
            print("  because it is one of the best-loved movies of its kind")

        if not ask("Have you seen it? [y/n]: ", {"y": True, "n": False}):
            print("Enjoy!")
            return
        liked = ask("Did you like it? [y/n]: ", {"y": True, "n": False})
        session.answer(pick.movie_id, liked)
    print("\nThat is every movie I can suggest in this genre.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a few questions, get a movie.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    if not args.db.exists():
        parser.error(f"{args.db} not found; run: python -m recommender.load_data")
    if not args.model.exists():
        parser.error(f"{args.model} not found; run: python -m recommender.similarity")

    with closing(sqlite3.connect(args.db)) as conn:
        recommender = Recommender(conn, ItemModel.load(args.model))
        picker = QuestionPicker(conn, recommender)
        titles = load_titles(conn)

    try:
        genre = ask_genre(recommender.genres)
        play(QuizSession(recommender, picker, genre), titles)
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")


if __name__ == "__main__":
    main()
