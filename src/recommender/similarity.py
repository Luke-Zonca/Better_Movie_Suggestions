"""Train the item-item model: which movies are liked by the same people?

Usage:
    python -m recommender.similarity
"""

import argparse
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from recommender.load_data import DEFAULT_DB_PATH

DEFAULT_MODEL_PATH = Path("models/item_item.npz")

# Movies with fewer ratings are left out of the model: too little evidence.
MIN_RATINGS = 20
# The `k` in sim * n / (n + k). Higher means more shared raters are needed
# before a similarity is trusted.
SHRINKAGE = 100
NUM_NEIGHBORS = 100

# Similarities are computed for this many movies at a time, because the full
# movie-by-movie table would not fit in memory for the 32M dataset.
BLOCK_SIZE = 1_000


@dataclass(frozen=True)
class ItemModel:
    """The strongest neighbors of each movie.

    `neighbors[i, j]` is how similar movie_ids[j] is to movie_ids[i], or 0 if j is
    not among i's top neighbors.
    """

    movie_ids: np.ndarray
    neighbors: sparse.csr_array

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            movie_ids=self.movie_ids,
            data=self.neighbors.data,
            indices=self.neighbors.indices,
            indptr=self.neighbors.indptr,
        )

    @classmethod
    def load(cls, path: Path) -> "ItemModel":
        with np.load(path) as file:
            movie_ids = file["movie_ids"]
            size = len(movie_ids)
            neighbors = sparse.csr_array(
                (file["data"], file["indices"], file["indptr"]), shape=(size, size)
            )
        return cls(movie_ids, neighbors)


def load_centered_ratings(
    conn: sqlite3.Connection, min_ratings: int
) -> tuple[np.ndarray, sparse.csc_array, sparse.csc_array]:
    """Return (movie_ids, centered, rated), the last two as user-by-movie matrices.

    `centered` holds each rating minus that user's average, so a 4 from a harsh
    critic counts for more than a 4 from someone who gives everything a 4.
    `rated` holds a 1 wherever a rating exists.
    """
    ratings = pd.read_sql_query("SELECT user_id, movie_id, rating FROM ratings", conn)
    user_means = ratings.groupby("user_id")["rating"].transform("mean")
    ratings["centered"] = ratings["rating"] - user_means

    counts = ratings["movie_id"].value_counts()
    ratings = ratings[ratings["movie_id"].isin(counts[counts >= min_ratings].index)]

    # factorize turns ids into row and column positions: 0, 1, 2, ...
    rows, users = pd.factorize(ratings["user_id"])
    cols, movie_ids = pd.factorize(ratings["movie_id"], sort=True)
    shape = (len(users), len(movie_ids))
    centered = sparse.csc_array((ratings["centered"], (rows, cols)), shape=shape)
    rated = sparse.csc_array((np.ones(len(ratings)), (rows, cols)), shape=shape)
    return np.asarray(movie_ids), centered, rated


def train(
    conn: sqlite3.Connection,
    min_ratings: int = MIN_RATINGS,
    shrinkage: float = SHRINKAGE,
    num_neighbors: int = NUM_NEIGHBORS,
) -> ItemModel:
    """Compute shrunk cosine similarities and keep each movie's top neighbors."""
    movie_ids, centered, rated = load_centered_ratings(conn, min_ratings)
    num_movies = len(movie_ids)

    # Scale each column to length 1, so a dot product of two columns is a cosine.
    lengths = np.sqrt(centered.power(2).sum(axis=0))
    lengths[lengths == 0] = 1  # every rater was neutral; avoid dividing by zero
    unit = sparse.csc_array(centered @ sparse.diags_array(1 / lengths))

    blocks = []
    for start in range(0, num_movies, BLOCK_SIZE):
        block = slice(start, min(start + BLOCK_SIZE, num_movies))
        cosine = (unit[:, block].T @ unit).toarray()
        shared = (rated[:, block].T @ rated).toarray()
        # shared + shrinkage is 0 only when both are, and then cosine is 0 too.
        similarity = cosine * shared / np.maximum(shared + shrinkage, 1)

        rows = np.arange(similarity.shape[0])
        similarity[rows, rows + start] = 0  # a movie is not its own neighbor

        keep = min(num_neighbors, num_movies)
        top = np.argpartition(-similarity, keep - 1, axis=1)[:, :keep]
        values = np.take_along_axis(similarity, top, axis=1)
        # Only positive similarities are evidence of shared taste.
        is_positive = values > 0
        blocks.append(
            sparse.csr_array(
                (values[is_positive], (np.nonzero(is_positive)[0], top[is_positive])),
                shape=similarity.shape,
            )
        )
    return ItemModel(movie_ids, sparse.csr_array(sparse.vstack(blocks)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the item-item model.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    if not args.db.exists():
        parser.error(f"{args.db} not found; run: python -m recommender.load_data")

    with closing(sqlite3.connect(args.db)) as conn:
        model = train(conn)
    model.save(args.model)
    print(
        f"Saved {args.model}: {len(model.movie_ids):,} movies, "
        f"{model.neighbors.nnz:,} neighbor links"
    )


if __name__ == "__main__":
    main()
