"""The quiz: ask about a few movies, then recommend one.

`QuizSession` holds all the logic and does no input or output, so the command
line below and the Streamlit app (app.py) can share it.

Usage:
    python -m recommender.quiz
    python -m recommender.quiz --letterboxd ~/Downloads/letterboxd-export.zip
"""

import argparse
import sqlite3
from collections.abc import Collection
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recommender.als import AlsModel
from recommender.datasets import DATASETS, Dataset, add_dataset_argument, require_file
from recommender.letterboxd import (
    ExportError,
    TasteProfile,
    TitleMatcher,
    build_profile,
    display_title,
    read_export,
)
from recommender.recommend import AlsRecommender, Answer, Recommendation, Recommender
from recommender.similarity import ItemModel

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
        rows = conn.execute("SELECT movie_id, num_ratings, variance FROM movie_stats")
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
    """One user's session. Call next_question/answer until done, then recommend.

    A `taste` profile from a Letterboxd export counts as answers already given, so
    the quiz gets shorter, or is skipped once there are enough of them.
    """

    def __init__(
        self,
        recommender: Recommender,
        picker: QuestionPicker,
        genre: str | None = None,
        rng: np.random.Generator | None = None,
        taste: TasteProfile | None = None,
    ) -> None:
        self.recommender = recommender
        self.picker = picker
        self.genre = genre
        self.rng = rng if rng is not None else np.random.default_rng()
        # Movies the model does not know are dropped: they cannot affect the result,
        # so they should not count towards the answers needed.
        known = {int(movie_id) for movie_id in recommender.model.movie_ids}
        self.profile: dict[int, Answer] = {
            id_: Answer(liked)
            for id_, liked in (taste.liked if taste else {}).items()
            if id_ in known
        }
        self.watched = taste.watched if taste else frozenset()
        self.shown: set[int] = set()  # questions and recommendations
        self.num_questions = 0

    @property
    def quiz_finished(self) -> bool:
        has_enough = len(self.profile) >= ANSWERS_NEEDED and Answer.LIKED in self.profile.values()
        return has_enough or self.num_questions >= MAX_QUESTIONS

    def next_question(self) -> int | None:
        """Return the next movie to ask about, or None when the quiz is over."""
        if self.quiz_finished:
            return None
        asked = self.shown | set(self.profile)
        movie_id = self.picker.pick(self.rng, self.genre, asked=asked)
        if movie_id is not None:
            self.shown.add(movie_id)
            self.num_questions += 1
        return movie_id

    def answer(self, movie_id: int, answer: Answer | bool | None) -> None:
        """Record an answer. None means "haven't seen", which tells us nothing."""
        if movie_id not in self.shown:
            raise ValueError(f"movie {movie_id} has not been shown")
        if answer is not None:
            self.profile[movie_id] = Answer(answer)

    def recommend(self) -> Recommendation | None:
        """Return one movie not shown before, or None if the genre has run out."""
        picks = self.recommender.recommend(
            self.profile, self.genre, exclude=self.shown | self.watched
        )
        if not picks:
            return None
        self.shown.add(picks[0].movie_id)
        return picks[0]


@dataclass(frozen=True)
class Engine:
    """Everything needed to run sessions, loaded once and shared by all of them."""

    recommender: Recommender
    picker: QuestionPicker
    matcher: TitleMatcher
    titles: dict[int, str]  # "The Matrix (1999)"
    imdb_ids: dict[int, str]

    def start(
        self, genre: str | None = None, taste: TasteProfile | None = None
    ) -> QuizSession:
        return QuizSession(self.recommender, self.picker, genre, taste=taste)


def load_engine(dataset: Dataset) -> Engine:
    """Load a trained model and everything else a session needs from the database."""
    model = ItemModel.load(dataset.item_model_path)
    options = {"min_ratings": dataset.min_ratings, "prior_weight": dataset.prior_weight}
    with closing(sqlite3.connect(dataset.db_path)) as conn:
        if dataset.use_als:
            als = AlsModel.load(dataset.als_model_path)
            recommender = AlsRecommender(conn, model, als, **options)
        else:
            recommender = Recommender(conn, model, **options)
        rows = conn.execute("SELECT movie_id, title, year, imdb_id FROM movies").fetchall()
        return Engine(
            recommender=recommender,
            picker=QuestionPicker(conn, recommender),
            matcher=TitleMatcher(conn),
            titles={movie_id: display_title(title, year) for movie_id, title, year, _ in rows},
            imdb_ids={movie_id: imdb_id for movie_id, _, _, imdb_id in rows if imdb_id},
        )


# What to type for each answer on the command line.
ANSWER_KEYS = {"y": Answer.LIKED, "o": Answer.OK, "n": Answer.DISLIKED}


def ask(prompt: str, choices: dict[str, Answer | bool | None]) -> Answer | bool | None:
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
    if not session.quiz_finished:
        print("\nHave you seen these?")
        print("y = liked, o = it was OK, n = didn't like, s = haven't seen\n")
    while (movie_id := session.next_question()) is not None:
        answer = ask(f"  {titles[movie_id]} [y/o/n/s]: ", ANSWER_KEYS | {"s": None})
        session.answer(movie_id, answer)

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
        answer = ask("Did you like it? (o = it was OK) [y/o/n]: ", ANSWER_KEYS)
        session.answer(pick.movie_id, answer)
    print("\nThat is every movie I can suggest in this genre.")


def describe_match(taste: TasteProfile) -> str:
    """Summarize how much of an export was recognized, listing what was not."""
    matched = taste.num_films - len(taste.unmatched)
    lines = [f"Matched {matched} of {taste.num_films} films ({taste.match_rate:.0%})."]
    if taste.unmatched:
        lines.append("Not found, often because they are newer than the dataset:")
        lines += [f"  {film}" for film in taste.unmatched]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a few questions, get a movie.")
    add_dataset_argument(parser)
    parser.add_argument("--letterboxd", type=Path, help="your export: the zip or its folder")
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    require_file(parser, dataset.db_path, "load_data", args.dataset)
    require_file(parser, dataset.item_model_path, "similarity", args.dataset)
    if dataset.use_als:
        require_file(parser, dataset.als_model_path, "als", args.dataset)

    export = None
    if args.letterboxd:
        try:
            export = read_export(args.letterboxd.expanduser())
        except (ExportError, OSError) as error:
            parser.error(str(error))

    engine = load_engine(dataset)
    taste = build_profile(export, engine.matcher) if export else None
    if taste:
        print(describe_match(taste) + "\n")
    try:
        genre = ask_genre(engine.recommender.genres)
        play(engine.start(genre, taste), engine.titles)
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")


if __name__ == "__main__":
    main()
