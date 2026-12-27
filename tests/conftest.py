"""Tiny hand-written MovieLens datasets, so tests need no download."""

import sqlite3
from contextlib import closing

import pytest

from recommender.load_data import build_database
from recommender.quiz import QuestionPicker
from recommender.recommend import Recommender
from recommender.similarity import train

MOVIES = """movieId,title,genres
1,Toy Story (1995),Animation|Comedy
2,"Matrix, The (1999)",Action|Sci-Fi
3,Obscure Gem (2001) ,Comedy
4,Moonlight,(no genres listed)
"""

LINKS = """movieId,imdbId,tmdbId
1,0114709,862
2,0133093,603
3,0000003,
4,4975722,376867
"""

# Toy Story: 5, 5, 4. The Matrix: 3, 3. Obscure Gem: a single perfect 5.
RATINGS = """userId,movieId,rating,timestamp
1,1,5.0,1
1,2,3.0,1
1,3,5.0,1
2,1,5.0,1
2,2,3.0,1
3,1,4.0,1
"""


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "ml-tiny"
    folder.mkdir()
    (folder / "movies.csv").write_text(MOVIES, encoding="utf-8")
    (folder / "links.csv").write_text(LINKS, encoding="utf-8")
    (folder / "ratings.csv").write_text(RATINGS, encoding="utf-8")
    return folder


@pytest.fixture
def db_path(data_dir, tmp_path):
    path = tmp_path / "test.db"
    build_database(data_dir, path)
    return path


@pytest.fixture
def conn(db_path):
    with closing(sqlite3.connect(db_path)) as connection:
        yield connection


ACTION_MOVIES = range(1, 9)
ROMANCE_MOVIES = range(11, 19)


@pytest.fixture
def taste_db(tmp_path):
    """Eight users: four love action and dislike romance, four the reverse.

    Movies 1-8 are action, 11-18 are romance, and everyone has rated everything.
    The small +/- 0.5 differences stop the ratings from being identical.
    """
    movies, links, ratings = ["movieId,title,genres"], ["movieId,imdbId,tmdbId"], []
    for movie_id in [*ACTION_MOVIES, *ROMANCE_MOVIES]:
        genre = "Action" if movie_id in ACTION_MOVIES else "Romance"
        movies.append(f"{movie_id},Movie {movie_id} (2000),{genre}")
        links.append(f"{movie_id},{movie_id:07},{movie_id}")
    for user_id in range(1, 9):
        loves_action = user_id <= 4
        for movie_id in [*ACTION_MOVIES, *ROMANCE_MOVIES]:
            base = 4.5 if (movie_id in ACTION_MOVIES) == loves_action else 1.5
            nudge = 0.5 if (user_id + movie_id) % 3 == 0 else 0
            ratings.append(f"{user_id},{movie_id},{base - nudge},1")

    folder = tmp_path / "ml-taste"
    folder.mkdir()
    (folder / "movies.csv").write_text("\n".join(movies), encoding="utf-8")
    (folder / "links.csv").write_text("\n".join(links), encoding="utf-8")
    (folder / "ratings.csv").write_text(
        "\n".join(["userId,movieId,rating,timestamp", *ratings]), encoding="utf-8"
    )
    path = tmp_path / "taste.db"
    build_database(folder, path)
    return path


@pytest.fixture
def recommender(taste_db):
    with closing(sqlite3.connect(taste_db)) as connection:
        model = train(connection, min_ratings=1)
        return Recommender(connection, model, min_ratings=1)


@pytest.fixture
def picker(taste_db, recommender):
    with closing(sqlite3.connect(taste_db)) as connection:
        return QuestionPicker(connection, recommender)
