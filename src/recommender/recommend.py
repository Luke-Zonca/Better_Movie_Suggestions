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
from pathlib import Path

import numpy as np

from recommender.load_data import DEFAULT_DB_PATH
from recommender.similarity import ItemModel

# Both values suit ml-latest-small (610 users). Raise them for the 32M dataset.
MIN_RATINGS = 20
PRIOR_WEIGHT = 50

# How much a disliked movie counts against its neighbors, compared to a like.
# Full weight (1.0) made results worse in cross-validation on the training users:
# even a movie someone disliked says something about the kind of movies they watch.
DISLIKE_WEIGHT = 0.25
# Extra credit for each liked movie a candidate is connected to beyond the first.
# 0.25 means a candidate linked to three liked movies scores 50% higher.
CONNECTION_BONUS = 0.25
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
    SELECT AVG(rating) AS mean_rating FROM ratings
),
stats AS (
    SELECT movie_id,
           COUNT(*)    AS num_ratings,
           AVG(rating) AS avg_rating,
           SUM(rating) AS sum_ratings
    FROM ratings
    GROUP BY movie_id
    HAVING COUNT(*) >= :min_ratings
)
SELECT m.movie_id, m.title, m.year, s.num_ratings, s.avg_rating,
       (s.sum_ratings + :prior_weight * o.mean_rating)
           / (s.num_ratings + :prior_weight) AS score
FROM stats s
JOIN movies m ON m.movie_id = s.movie_id
CROSS JOIN overall o
WHERE :genre IS NULL
   OR EXISTS (
       SELECT 1
       FROM movie_genres mg
       JOIN genres g ON g.genre_id = mg.genre_id
       WHERE mg.movie_id = m.movie_id AND g.name = :genre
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
    min_ratings: int = MIN_RATINGS,
    prior_weight: float = PRIOR_WEIGHT,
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
class Recommendation:
    movie_id: int
    # Liked movies that led here, strongest first. Empty for a baseline pick.
    because_of: tuple[int, ...] = ()


class Recommender:
    """Scores movies for one user at a time, given what they liked and disliked."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        model: ItemModel,
        dislike_weight: float = DISLIKE_WEIGHT,
        connection_bonus: float = CONNECTION_BONUS,
        min_ratings: int = MIN_RATINGS,
    ) -> None:
        self.model = model
        self.dislike_weight = dislike_weight
        self.connection_bonus = connection_bonus
        self.genres = list_genres(conn)
        self._position = {int(id_): i for i, id_ in enumerate(model.movie_ids)}

        # Everything is read up front, so the connection is not needed later.
        self._popular = {
            genre: [
                movie.movie_id
                for movie in popular_movies(conn, genre, limit=None, min_ratings=min_ratings)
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

    def in_genre(self, genre: str | None) -> np.ndarray:
        """Return True/False for each movie in the model. None means "anything"."""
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
        profile: Mapping[int, bool],
        genre: str | None = None,
        limit: int = 1,
        exclude: Collection[int] = (),
    ) -> list[Recommendation]:
        """Return the best movies for a user, best first.

        `profile` maps movie ids to True (liked) or False (didn't like). Movies in
        the profile are never recommended, and neither are those in `exclude`.
        """
        allowed = self.in_genre(genre).copy()
        skip = set(exclude) | set(profile)
        allowed[self.positions(skip)] = False

        liked = self.positions([id_ for id_, is_liked in profile.items() if is_liked])
        disliked = self.positions([id_ for id_, is_liked in profile.items() if not is_liked])

        # One row per liked movie, one column per candidate.
        from_liked = self.model.neighbors[liked].toarray()
        from_disliked = self.model.neighbors[disliked].toarray()
        connections = (from_liked > 0).sum(axis=0)
        bonus = 1 + self.connection_bonus * np.maximum(connections - 1, 0)
        scores = (
            from_liked.sum(axis=0) * bonus
            - self.dislike_weight * from_disliked.sum(axis=0)
        )

        # A candidate must be linked to a liked movie and score above zero.
        candidates = np.flatnonzero(allowed & (connections > 0) & (scores > 0))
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the most popular movies.")
    parser.add_argument("--genre", help='for example "Comedy"; omit for anything')
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    # sqlite3.connect would silently create an empty database.
    if not args.db.exists():
        parser.error(f"{args.db} not found; run: python -m recommender.load_data")

    with closing(sqlite3.connect(args.db)) as conn:
        genres = list_genres(conn)
        if args.genre is not None and args.genre not in genres:
            parser.error(f"unknown genre; choose from: {', '.join(genres)}")
        movies = popular_movies(conn, args.genre, args.limit)

    print("score  avg   ratings  movie")
    for movie in movies:
        year = f" ({movie.year})" if movie.year else ""
        print(
            f"{movie.score:.2f}   {movie.avg_rating:.2f}  {movie.num_ratings:>7,}"
            f"  {movie.title}{year}"
        )


if __name__ == "__main__":
    main()
