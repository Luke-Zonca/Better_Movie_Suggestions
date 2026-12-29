"""Pick movies to recommend: a popularity baseline and a personalised model.

- `popular_movies` ignores the user's taste. It is the fallback when we know
  nothing about someone, and the score every smarter model has to beat.
- `Recommender` uses the item-item model to find movies liked by the people who
  liked the same movies as the user.

Usage (baseline only; see quiz.py for the full loop):
    python -m recommender.recommend --genre Comedy
"""

import argparse
import sqlite3
from collections.abc import Collection, Mapping
from contextlib import closing
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from recommender.als import AlsModel
from recommender.datasets import DATASETS, SMALL, add_dataset_argument, require_file
from recommender.similarity import ItemModel

# How much a disliked movie counts against its neighbors, compared to a like.
# Full weight (1.0) made results worse in cross-validation on the training users:
# even a movie someone disliked says something about the kind of movies they watch.
DISLIKE_WEIGHT = 0.25
# How much an "it was OK" counts next to a like. Tried from 0 to 1 on 2,000 validation
# users of the 32M dataset: a small pull beat ignoring it or counting it in full.
# Counting likes for more made no difference, and pushing harder on dislikes did worse.
OK_WEIGHT = 0.25
# Extra credit for each liked movie a candidate is connected to beyond the first.
# 0.25 means a candidate linked to three liked movies scores 50% higher.
CONNECTION_BONUS = 0.25
# The bonus stops growing after this many connections. The quiz never gets this
# far, but an uploaded profile can hold hundreds of likes.
MAX_CONNECTIONS = 3
# How much more a rating counts when it is in the genre the user picked.
GENRE_WEIGHT = 2.0
# ALS gave a fifth of all people the same first pick, so two things make picks more
# personal: answers pull this much harder than in training (where alpha is 5), and a
# movie's score is divided by its number of ratings to the power of FAME_PENALTY.
# Together they halved that share on 2,000 validation users, and people liked the picks
# they had seen just as often.
STRONG_PULL = 40.0
FAME_PENALTY = 0.3
# Long profiles already give varied picks, and the same settings made those worse. So
# both effects fade once someone has given more answers than this.
FULL_EFFECT_ANSWERS = 5
# With fewer personalised candidates than this, use the baseline instead.
MIN_CANDIDATES = 5

# A plain average would rank a movie with one 5-star rating first. Instead, each
# movie starts with `prior_weight` imaginary ratings at the overall average, and
# real ratings gradually outweigh them:
#
#   score = (sum of ratings + prior_weight * overall average)
#           / (number of ratings + prior_weight)
#
# The genre filter uses EXISTS rather than a join so that a movie with several
# genres still counts each of its ratings only once.
POPULAR_MOVIES_SQL = """
WITH overall AS (
    SELECT SUM(num_ratings * avg_rating) / SUM(num_ratings) AS mean_rating
    FROM movie_stats
)
SELECT m.movie_id, m.title, m.year, s.num_ratings, s.avg_rating,
       (s.num_ratings * s.avg_rating + :prior_weight * o.mean_rating)
           / (s.num_ratings + :prior_weight) AS score
FROM movie_stats s
JOIN movies m ON m.movie_id = s.movie_id
CROSS JOIN overall o
WHERE s.num_ratings >= :min_ratings
  AND (
      :genre IS NULL
      OR EXISTS (
          SELECT 1
          FROM movie_genres mg
          JOIN genres g ON g.genre_id = mg.genre_id
          WHERE mg.movie_id = m.movie_id AND g.name = :genre
      )
  )
ORDER BY score DESC, s.num_ratings DESC, m.movie_id
"""


@dataclass(frozen=True)
class PopularMovie:
    movie_id: int
    title: str
    year: int | None
    num_ratings: int
    avg_rating: float
    score: float


def list_genres(conn: sqlite3.Connection) -> list[str]:
    """Return all genre names in alphabetical order."""
    return [name for (name,) in conn.execute("SELECT name FROM genres ORDER BY name")]


def popular_movies(
    conn: sqlite3.Connection,
    genre: str | None = None,
    limit: int | None = 10,
    exclude: Collection[int] = (),
    min_ratings: int = SMALL.min_ratings,
    prior_weight: float = SMALL.prior_weight,
) -> list[PopularMovie]:
    """Return the top movies, best first. `genre=None` means "anything".

    `limit=None` returns all of them.
    `exclude` holds movie ids to skip: already shown, or already watched.
    """
    if genre is not None and genre not in list_genres(conn):
        raise ValueError(f"unknown genre: {genre!r}")

    rows = conn.execute(
        POPULAR_MOVIES_SQL,
        {"genre": genre, "min_ratings": min_ratings, "prior_weight": prior_weight},
    )
    # Excluding here, not in SQL, avoids building a query with thousands of ids
    # when someone uploads a long watched list.
    excluded = set(exclude)
    movies = [PopularMovie(*row) for row in rows if row[0] not in excluded]
    return movies[:limit]


@dataclass(frozen=True)
class Mood:
    """A group of genres, for people who do not know which genre they want.

    A movie fits if it has any of the `wanted` genres and none of the `unwanted`
    ones. Without the second rule Pulp Fiction would be "light", as it is tagged
    Comedy.
    """

    wanted: frozenset[str]
    unwanted: frozenset[str]

    def fits(self, genres: Collection[str]) -> bool:
        return not self.wanted.isdisjoint(genres) and self.unwanted.isdisjoint(genres)


MOODS = {
    "Something light": Mood(
        frozenset({"Comedy", "Romance", "Animation", "Children", "Musical"}),
        frozenset({"Crime", "Drama", "Horror", "Mystery", "Thriller", "War"}),
    ),
    "Something moving": Mood(
        frozenset({"Drama"}),
        frozenset({"Action", "Crime", "Horror", "Mystery", "Sci-Fi", "Thriller"}),
    ),
    "Something intense": Mood(
        frozenset({"Crime", "Horror", "Mystery", "Thriller", "War"}),
        frozenset({"Comedy", "Children", "Animation", "Musical"}),
    ),
    "An adventure": Mood(
        frozenset({"Adventure", "Fantasy", "Sci-Fi", "Western"}),
        frozenset({"Horror"}),
    ),
}


class Answer(IntEnum):
    """What someone thought of a movie. True and False also work, as 1 and 0."""

    DISLIKED = 0
    LIKED = 1
    OK = 2


@dataclass(frozen=True)
class Recommendation:
    movie_id: int
    # Liked movies that led here, strongest first. Empty for a baseline pick.
    because_of: tuple[int, ...] = ()
    next_in_series: bool = False  # of a series they like
    branched_out: bool = False  # outside the genre they chose


class Recommender:
    """Scores movies for one user at a time, given what they liked and disliked."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        model: ItemModel,
        dislike_weight: float = DISLIKE_WEIGHT,
        connection_bonus: float = CONNECTION_BONUS,
        max_connections: int = MAX_CONNECTIONS,
        genre_weight: float = GENRE_WEIGHT,
        min_ratings: int = SMALL.min_ratings,
        prior_weight: float = SMALL.prior_weight,
    ) -> None:
        self.model = model
        self.dislike_weight = dislike_weight
        self.connection_bonus = connection_bonus
        self.max_connections = max_connections
        self.genre_weight = genre_weight
        self.genres = list_genres(conn)
        self._position = {int(id_): i for i, id_ in enumerate(model.movie_ids)}

        # Everything is read up front, so the connection is not needed later.
        self._popular = {
            genre: [
                movie.movie_id
                for movie in popular_movies(
                    conn, genre, None, min_ratings=min_ratings, prior_weight=prior_weight
                )
            ]
            for genre in [None, *self.genres]
        }
        self._in_genre = {
            genre: np.zeros(len(model.movie_ids), dtype=bool) for genre in self.genres
        }
        links = conn.execute(
            "SELECT mg.movie_id, g.name FROM movie_genres mg "
            "JOIN genres g ON g.genre_id = mg.genre_id"
        )
        for movie_id, genre in links:
            if movie_id in self._position:
                self._in_genre[genre][self._position[movie_id]] = True
        self._add_moods()

    def _add_moods(self) -> None:
        """Make each mood work anywhere a genre does."""
        by_movie = {
            int(movie_id): {genre for genre in self.genres if self._in_genre[genre][i]}
            for i, movie_id in enumerate(self.model.movie_ids)
        }
        for name, mood in MOODS.items():
            fitting = {id_ for id_, genres in by_movie.items() if mood.fits(genres)}
            self._in_genre[name] = np.isin(self.model.movie_ids, list(fitting))
            self._popular[name] = [id_ for id_ in self._popular[None] if id_ in fitting]

    def in_genre(self, genre: str | None) -> np.ndarray:
        """Return True/False for each movie in the model.

        `genre` can also be one of the MOODS. None means "anything".
        """
        if genre is None:
            return np.ones(len(self.model.movie_ids), dtype=bool)
        if genre not in self._in_genre:
            raise ValueError(f"unknown genre: {genre!r}")
        return self._in_genre[genre]

    def positions(self, movie_ids: Collection[int]) -> list[int]:
        """Return the model's row numbers for these movies, skipping unknown ones."""
        return [self._position[id_] for id_ in movie_ids if id_ in self._position]

    def recommend(
        self,
        profile: Mapping[int, Answer | bool],
        genre: str | None = None,
        limit: int = 1,
        exclude: Collection[int] = (),
    ) -> list[Recommendation]:
        """Return the best movies for a user, best first.

        `profile` maps movie ids to answers. Movies in the profile are never
        recommended, and neither are those in `exclude`.
        """
        allowed = self.in_genre(genre).copy()
        skip = set(exclude) | set(profile)
        allowed[self.positions(skip)] = False

        liked, ok, disliked = (
            self.positions([id_ for id_, given in profile.items() if given == answer])
            for answer in (Answer.LIKED, Answer.OK, Answer.DISLIKED)
        )

        if not liked:
            return self._fallback(genre, limit, skip)

        scores, from_liked = self._score(liked, ok, disliked, genre)
        candidates = np.flatnonzero(allowed & (scores > 0))
        if len(candidates) < MIN_CANDIDATES:
            return self._fallback(genre, limit, skip)

        best = candidates[np.argsort(-scores[candidates], kind="stable")][:limit]
        return [
            Recommendation(
                int(self.model.movie_ids[column]),
                self._reasons(liked, from_liked[:, column]),
            )
            for column in best
        ]

    def _score(
        self, liked: list[int], ok: list[int], disliked: list[int], genre: str | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (each movie's score, how much each liked movie contributed to it).

        A score of zero or less means "not a candidate".
        """
        importance = np.where(self.in_genre(genre), self.genre_weight, 1.0)

        # One row per liked movie, one column per candidate.
        from_liked = self.model.neighbors[liked].toarray() * importance[liked, None]
        from_ok = self.model.neighbors[ok].toarray() * importance[ok, None]
        from_disliked = (
            self.model.neighbors[disliked].toarray() * importance[disliked, None]
        )
        connections = (from_liked > 0).sum(axis=0)
        extra = np.clip(connections, 1, self.max_connections) - 1
        bonus = 1 + self.connection_bonus * extra
        scores = (
            from_liked.sum(axis=0) * bonus
            + OK_WEIGHT * from_ok.sum(axis=0)
            - self.dislike_weight * from_disliked.sum(axis=0)
        )
        scores[connections == 0] = 0
        return scores, from_liked

    def _reasons(self, liked: list[int], similarities: np.ndarray) -> tuple[int, ...]:
        """Return the (at most two) liked movies most similar to a candidate."""
        strongest = np.argsort(-similarities)[:2]
        return tuple(
            int(self.model.movie_ids[liked[i]]) for i in strongest if similarities[i] > 0
        )

    def _fallback(
        self, genre: str | None, limit: int, skip: set[int]
    ) -> list[Recommendation]:
        ranked = (id_ for id_ in self._popular[genre] if id_ not in skip)
        return [Recommendation(id_) for id_, _ in zip(ranked, range(limit))]


class AlsRecommender(Recommender):
    """The same rules and fallback, but scored by matrix factorization."""

    def __init__(
        self, conn: sqlite3.Connection, model: ItemModel, als: AlsModel, **options
    ) -> None:
        super().__init__(conn, model, **options)
        if not np.array_equal(als.movie_ids, model.movie_ids):
            raise ValueError("the two models were trained on different movies")
        self.als = als
        counts = dict(conn.execute("SELECT movie_id, num_ratings FROM movie_stats"))
        self._num_ratings = np.array([counts[int(id_)] for id_ in als.movie_ids], dtype=float)

    def _score(
        self, liked: list[int], ok: list[int], disliked: list[int], genre: str | None
    ) -> tuple[np.ndarray, np.ndarray]:
        effect = min(1, FULL_EFFECT_ANSWERS / len([*liked, *ok, *disliked]))
        alpha = self.als.alpha + (STRONG_PULL - self.als.alpha) * effect
        parts = self.als.contributions(liked, disliked, ok, OK_WEIGHT, alpha)
        parts = parts / self._num_ratings ** (FAME_PENALTY * effect)
        return parts.sum(axis=0), parts[: len(liked)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the most popular movies.")
    parser.add_argument("--genre", help='for example "Comedy"; omit for anything')
    parser.add_argument("--limit", type=int, default=10)
    add_dataset_argument(parser)
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    # Without this check, sqlite3.connect would silently create an empty database.
    require_file(parser, dataset.db_path, "load_data", args.dataset)

    with closing(sqlite3.connect(dataset.db_path)) as conn:
        genres = list_genres(conn)
        if args.genre is not None and args.genre not in genres:
            parser.error(f"unknown genre; choose from: {', '.join(genres)}")
        movies = popular_movies(
            conn,
            args.genre,
            args.limit,
            min_ratings=dataset.min_ratings,
            prior_weight=dataset.prior_weight,
        )

    print("score  avg   ratings  movie")
    for movie in movies:
        year = f" ({movie.year})" if movie.year else ""
        print(
            f"{movie.score:.2f}   {movie.avg_rating:.2f}  {movie.num_ratings:>7,}"
            f"  {movie.title}{year}"
        )


if __name__ == "__main__":
    main()
