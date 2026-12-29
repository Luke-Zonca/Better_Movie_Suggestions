"""Matrix factorization with ALS, to compare against the item-item model.

ALS (alternating least squares) gives every user and every movie a short list of
numbers, called factors, such that a user's factors multiplied by a movie's factors
is high when the user liked the movie. Only the movie factors are kept: a new user's
are worked out on the spot from their answers.

Usage:
    python -m recommender.als --dataset 32m
"""

import argparse
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from recommender.datasets import DATASETS, SMALL, add_dataset_argument, require_file
from recommender.similarity import load_centered_ratings

# Chosen on 1,000 validation users of the 32M dataset. More factors did no better.
FACTORS = 32
ALPHA = 5.0  # how much more a like counts than a movie the user never rated
ITERATIONS = 15


@dataclass(frozen=True)
class AlsModel:
    movie_ids: np.ndarray
    factors: np.ndarray  # one row per movie
    alpha: float
    regularization: float

    def __post_init__(self) -> None:
        # The part of the equations below that is the same for every user.
        size = self.factors.shape[1]
        gram = self.factors.T @ self.factors + self.regularization * np.eye(size)
        object.__setattr__(self, "_gram", gram)

    def contributions(
        self,
        liked: list[int],
        disliked: list[int],
        ok: Sequence[int] = (),
        ok_weight: float = 0.0,
        alpha: float | None = None,
    ) -> np.ndarray:
        """Score every movie for a new user, split by which movie it came from.

        This is the ALS user step. The user's factors x solve A x = b, where
            A = gram + (alpha - 1) * sum of f f^T over the rated movies' factors f
            b = alpha * sum of (pull * f) over the liked and OK movies
        and pull is 1 for a like and `ok_weight` for an OK. Because b is a sum over
        movies, so are the scores. That gives the "because you liked X" reason. The
        rows are the liked movies in order, then the OK ones.

        A higher `alpha` than in training lets this person's answers pull harder.
        """
        alpha = self.alpha if alpha is None else alpha
        rated = self.factors[[*liked, *ok, *disliked]]
        pull = np.array([1.0] * len(liked) + [ok_weight] * len(ok))
        a = self._gram + (alpha - 1) * rated.T @ rated
        users = np.linalg.solve(a, alpha * pull * self.factors[[*liked, *ok]].T)
        return users.T @ self.factors.T

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            movie_ids=self.movie_ids,
            factors=self.factors,
            alpha=self.alpha,
            regularization=self.regularization,
        )

    @classmethod
    def load(cls, path: Path) -> "AlsModel":
        with np.load(path) as file:
            return cls(
                file["movie_ids"],
                file["factors"],
                float(file["alpha"]),
                float(file["regularization"]),
            )


def train_als(
    conn: sqlite3.Connection,
    min_ratings: int = SMALL.min_ratings,
    regularization: float = SMALL.als_regularization,
    factors: int = FACTORS,
    alpha: float = ALPHA,
    iterations: int = ITERATIONS,
) -> AlsModel:
    """Learn movie factors from who liked what."""
    # Imported here because only training needs this library, not the app.
    from implicit.als import AlternatingLeastSquares

    movie_ids, centered, _ = load_centered_ratings(conn, min_ratings)
    # A like is a rating at or above the user's own average, as in the quiz.
    liked = sparse.csr_matrix(centered)  # the type that implicit expects
    liked.data = (liked.data >= 0).astype("float32")
    liked.eliminate_zeros()

    trainer = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        alpha=alpha,
        iterations=iterations,
        random_state=0,
    )
    trainer.fit(liked, show_progress=False)
    return AlsModel(movie_ids, np.asarray(trainer.item_factors), alpha, regularization)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ALS model.")
    add_dataset_argument(parser)
    name = parser.parse_args().dataset
    dataset = DATASETS[name]
    require_file(parser, dataset.db_path, "load_data", name)

    with closing(sqlite3.connect(dataset.db_path)) as conn:
        model = train_als(conn, dataset.min_ratings, dataset.als_regularization)
    model.save(dataset.als_model_path)
    print(f"Saved {dataset.als_model_path}: {len(model.movie_ids):,} movies")


if __name__ == "__main__":
    main()
