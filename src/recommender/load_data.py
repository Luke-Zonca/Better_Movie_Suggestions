"""Load a MovieLens dataset (a folder of CSV files) into a SQLite database.

Usage:
    python -m recommender.load_data
    python -m recommender.load_data --dataset 32m
"""

import argparse
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from recommender.datasets import DATASETS, add_dataset_argument

# Ratings are read in pieces so the 32M-row file never has to fit in memory.
RATINGS_CHUNK_SIZE = 500_000

NO_GENRES = "(no genres listed)"

# Matches a year at the end of a title: "(1995)", or a TV run like "(2006-2007)"
# or "(2006-)". For a run we keep the first year.
YEAR_PATTERN = re.compile(r"\s*\((\d{4})(?:[-–]\d{0,4})?\)$")

CREATE_TABLES = """
CREATE TABLE movies (
    movie_id INTEGER PRIMARY KEY,
    title    TEXT NOT NULL,
    year     INTEGER,
    imdb_id  TEXT,
    tmdb_id  INTEGER
);
CREATE TABLE genres (
    genre_id INTEGER PRIMARY KEY,
    name     TEXT UNIQUE NOT NULL
);
CREATE TABLE movie_genres (
    movie_id INTEGER REFERENCES movies(movie_id),
    genre_id INTEGER REFERENCES genres(genre_id),
    PRIMARY KEY (movie_id, genre_id)
);
CREATE TABLE ratings (
    user_id  INTEGER NOT NULL,
    movie_id INTEGER NOT NULL REFERENCES movies(movie_id),
    rating   REAL NOT NULL,          -- 0.5 to 5.0
    PRIMARY KEY (user_id, movie_id)
);
-- Computed from ratings, so that nothing has to scan millions of rows at runtime.
CREATE TABLE movie_stats (
    movie_id    INTEGER PRIMARY KEY REFERENCES movies(movie_id),
    num_ratings INTEGER NOT NULL,
    avg_rating  REAL NOT NULL,
    variance    REAL NOT NULL
);
"""

FILL_STATS = """
INSERT INTO movie_stats (movie_id, num_ratings, avg_rating, variance)
SELECT movie_id, COUNT(*), AVG(rating),
       AVG(rating * rating) - AVG(rating) * AVG(rating)
FROM ratings
GROUP BY movie_id
"""

CREATE_INDEX = "CREATE INDEX idx_ratings_movie ON ratings(movie_id)"


def split_title(raw_title: str) -> tuple[str, int | None]:
    """Split "Toy Story (1995)" into ("Toy Story", 1995). The year may be missing."""
    title = raw_title.strip()
    match = YEAR_PATTERN.search(title)
    if match is None:
        return title, None
    return title[: match.start()], int(match.group(1))


def load_movies(conn: sqlite3.Connection, data_dir: Path) -> None:
    """Fill the movies, genres and movie_genres tables."""
    movies = pd.read_csv(data_dir / "movies.csv")
    # IMDb ids are text because they have leading zeros ("0114709").
    # "Int64" (capital I) is the pandas integer type that allows missing values.
    links = pd.read_csv(
        data_dir / "links.csv", dtype={"imdbId": "string", "tmdbId": "Int64"}
    )
    movies = movies.merge(links, on="movieId", how="left", validate="one_to_one")

    movie_rows = []
    genres_by_movie = {}
    for row in movies.itertuples(index=False):
        title, year = split_title(row.title)
        imdb_id = None if pd.isna(row.imdbId) else row.imdbId
        tmdb_id = None if pd.isna(row.tmdbId) else int(row.tmdbId)
        movie_rows.append((row.movieId, title, year, imdb_id, tmdb_id))
        # "No genres" means no rows in movie_genres, not a genre of its own.
        genres_by_movie[row.movieId] = (
            [] if row.genres == NO_GENRES else row.genres.split("|")
        )

    names = sorted({name for genres in genres_by_movie.values() for name in genres})
    genre_ids = {name: genre_id for genre_id, name in enumerate(names, start=1)}

    conn.executemany("INSERT INTO movies VALUES (?, ?, ?, ?, ?)", movie_rows)
    conn.executemany(
        "INSERT INTO genres (name, genre_id) VALUES (?, ?)", genre_ids.items()
    )
    conn.executemany(
        "INSERT INTO movie_genres VALUES (?, ?)",
        (
            (movie_id, genre_ids[name])
            for movie_id, genres in genres_by_movie.items()
            for name in genres
        ),
    )


def load_ratings(conn: sqlite3.Connection, data_dir: Path) -> None:
    """Fill the ratings table, one chunk at a time. Timestamps are not kept."""
    chunks = pd.read_csv(
        data_dir / "ratings.csv",
        usecols=["userId", "movieId", "rating"],
        chunksize=RATINGS_CHUNK_SIZE,
    )
    for chunk in chunks:
        # .tolist() converts numpy numbers to the plain Python ones sqlite3 expects.
        rows = zip(
            chunk["userId"].tolist(), chunk["movieId"].tolist(), chunk["rating"].tolist()
        )
        conn.executemany("INSERT INTO ratings VALUES (?, ?, ?)", rows)


def refresh_stats(conn: sqlite3.Connection) -> None:
    """Recompute movie_stats. Needed whenever the ratings change."""
    conn.execute("DELETE FROM movie_stats")
    conn.execute(FILL_STATS)


def build_database(data_dir: Path, db_path: Path) -> None:
    """Build the database from scratch, replacing any existing one.

    The new database is written to a temporary file and only moved into place
    once it is complete, so a failed load never damages a working database.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = db_path.with_name(db_path.name + ".tmp")
    temp_path.unlink(missing_ok=True)

    try:
        with closing(sqlite3.connect(temp_path)) as conn:
            # SQLite ignores REFERENCES unless this is switched on.
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(CREATE_TABLES)
            with conn:  # one transaction: commit at the end, roll back on error
                load_movies(conn, data_dir)
                load_ratings(conn, data_dir)
                refresh_stats(conn)
                # Indexing once at the end is faster than updating it per insert.
                conn.execute(CREATE_INDEX)
        temp_path.replace(db_path)
    finally:
        temp_path.unlink(missing_ok=True)


def count_rows(db_path: Path) -> dict[str, int]:
    """Return the number of rows in each table."""
    tables = ("movies", "genres", "movie_genres", "ratings")
    with closing(sqlite3.connect(db_path)) as conn:
        return {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in tables
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Load MovieLens CSVs into SQLite.")
    add_dataset_argument(parser)
    dataset = DATASETS[parser.parse_args().dataset]

    if not (dataset.csv_dir / "ratings.csv").exists():
        parser.error(f"no MovieLens CSVs in {dataset.csv_dir} (see README.md, Setup)")

    build_database(dataset.csv_dir, dataset.db_path)
    print(f"Built {dataset.db_path}")
    for table, count in count_rows(dataset.db_path).items():
        print(f"  {table:<13}{count:>12,}")


if __name__ == "__main__":
    main()
