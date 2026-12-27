import io
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from recommender import letterboxd
from recommender.letterboxd import (
    Export,
    ExportError,
    Film,
    TasteProfile,
    TitleMatcher,
    build_profile,
    display_title,
    liked_movies,
    normalize,
    read_export,
)
from recommender.quiz import QuizSession, describe_match

SAMPLE_EXPORT = Path(__file__).parent / "sample_export"
RATINGS_HEADER = "Date,Name,Year,Letterboxd URI,Rating\n"


def make_zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    buffer.seek(0)
    return buffer


# --- Reading ---


def test_reads_an_unzipped_folder():
    export = read_export(SAMPLE_EXPORT)
    assert export.ratings[Film("Se7en", 1995)] == 4.5
    assert len(export.ratings) == 12
    assert len(export.watched) == 15


def test_reads_a_zip_and_ignores_deleted_entries():
    export = read_export(
        make_zip(
            {
                "letterboxd-someone/ratings.csv": RATINGS_HEADER + "2024-01-01,1917,2019,x,4\n",
                "letterboxd-someone/deleted/ratings.csv": RATINGS_HEADER
                + "2024-01-01,Old,2000,x,1\n",
            }
        )
    )
    assert export.ratings == {Film("1917", 2019): 4.0}
    assert export.watched == {Film("1917", 2019)}


def test_blank_ratings_and_years_and_odd_names():
    rows = "2024-01-01,NA,,x,4\n2024-01-01,Unrated,2001,x,\n"
    export = read_export(make_zip({"ratings.csv": RATINGS_HEADER + rows}))
    assert export.ratings == {Film("NA", None): 4.0}


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (io.BytesIO(b"not a zip"), "not a readable zip"),
        (make_zip({"other.csv": "a,b\n"}), "No ratings.csv"),
        (make_zip({"ratings.csv": "Date,Title\n"}), "no column named Name, Year, Rating"),
        (make_zip({"ratings.csv": ""}), "could not be read"),
    ],
)
def test_bad_uploads_explain_the_problem(source, message):
    with pytest.raises(ExportError, match=message):
        read_export(source)


def test_oversized_files_are_refused(monkeypatch):
    monkeypatch.setattr(letterboxd, "MAX_FILE_BYTES", 10)
    with pytest.raises(ExportError, match="too large"):
        read_export(make_zip({"ratings.csv": RATINGS_HEADER}))


# --- Matching ---


@pytest.mark.parametrize(
    ("movielens", "letterboxd_name"),
    [
        ("Matrix, The", "The Matrix"),
        ("Dolce Vita, La", "La Dolce Vita"),
        ("Avventura, L'", "L'Avventura"),
        ("Léon", "Leon"),
        ("Episode I - The Phantom Menace", "Episode I – The Phantom Menace"),
        ("Fast & Furious", "Fast and Furious"),
        ("Three Colors: Red", "Three Colours: Red"),
        ("Crouching Tiger, Hidden Dragon", "Crouching Tiger, Hidden Dragon"),
    ],
)
def test_normalize_makes_titles_equal(movielens, letterboxd_name):
    assert normalize(movielens) == normalize(letterboxd_name)


@pytest.mark.parametrize(
    ("title", "year", "expected"),
    [
        ("Matrix, The", 1999, "The Matrix (1999)"),
        ("Seven (a.k.a. Se7en)", 1995, "Seven (1995)"),
        ("Boot, Das (Boat, The)", 1981, "Das Boot (1981)"),
        ("Avventura, L' (Adventure, The)", 1960, "L'Avventura (1960)"),
        ("(500) Days of Summer", 2009, "(500) Days of Summer (2009)"),
        ("Birdman: Or (The Unexpected Virtue)", 2014, "Birdman: Or (The Unexpected Virtue) (2014)"),
        ("Babylon 5", None, "Babylon 5"),
    ],
)
def test_display_title(title, year, expected):
    assert display_title(title, year) == expected


@pytest.fixture
def matcher():
    """A matcher over (id, title, year, number of ratings)."""
    movies = [
        (1, "Seven (a.k.a. Se7en)", 1995, 3),
        (2, "Star Wars: Episode IV - A New Hope", 1977, 3),
        (3, "Star Wars: Episode V - The Empire Strikes Back", 1980, 3),
        (4, "Emma", 1996, 1),
        (5, "Emma", 1996, 2),
        (6, "Halloween", 1978, 1),
        (7, "Halloween", 2007, 1),
        (8, "Moonlight", None, 1),
        (9, "Saga: One", 1990, 1),
        (10, "Saga: Two", 1990, 1),
    ]
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE movies (movie_id, title, year)")
        conn.execute("CREATE TABLE movie_stats (movie_id, num_ratings)")
        for movie_id, title, year, num_ratings in movies:
            conn.execute("INSERT INTO movies VALUES (?, ?, ?)", (movie_id, title, year))
            conn.execute("INSERT INTO movie_stats VALUES (?, ?)", (movie_id, num_ratings))
        return TitleMatcher(conn)


@pytest.mark.parametrize(
    ("name", "year", "expected"),
    [
        ("Se7en", 1995, [1]),
        ("Seven", 1996, [1]),  # one year off
        ("Seven", 1997, []),  # two years off
        ("Star Wars", 1977, [2]),
        ("The Empire Strikes Back", 1980, [3]),
        ("The Empire Strikes Back", 1981, []),  # part of a title needs the exact year
        ("Saga", 1990, []),  # could be either one
        ("Emma", 1996, [5, 4]),  # listed twice: most-rated first
        ("Halloween", 2007, [7]),
        ("Halloween", 2018, []),
        ("Halloween", None, []),
        ("Moonlight", 2016, [8]),
        ("Unknown Film", 2000, []),
    ],
)
def test_match(matcher, name, year, expected):
    assert matcher.match(Film(name, year)) == expected


# --- Profile ---


def test_few_ratings_use_the_fixed_cutoff():
    assert liked_movies({1: 3.5, 2: 3.0}) == {1: True, 2: False}


def test_many_ratings_use_the_users_own_average():
    generous = {movie_id: 5.0 for movie_id in range(9)} | {9: 4.0}
    assert liked_movies(generous)[9] is False  # below this user's average of 4.9


def test_build_profile(matcher):
    seven, emma, dune = Film("Se7en", 1995), Film("Emma", 1996), Film("Dune", 2021)
    export = Export({seven: 5.0, dune: 5.0}, frozenset({seven, emma, dune}))
    taste = build_profile(export, matcher)
    assert taste.liked == {1: True}
    assert taste.watched == {1, 4, 5}  # both copies of Emma
    assert taste.unmatched == (dune,)
    assert taste.match_rate == pytest.approx(2 / 3)
    assert "Matched 2 of 3 films (67%)" in describe_match(taste)
    assert "Dune (2021)" in describe_match(taste)


# --- In the quiz ---


def start(recommender, picker, liked, watched=()):
    taste = TasteProfile(liked, frozenset({*liked, *watched}), (), len(liked))
    return QuizSession(recommender, picker, rng=np.random.default_rng(0), taste=taste)


def test_enough_uploaded_ratings_skip_the_quiz(recommender, picker):
    session = start(recommender, picker, {1: True, 2: True, 11: False})
    assert session.next_question() is None
    assert session.recommend().because_of


def test_a_small_upload_shortens_the_quiz(recommender, picker):
    session = start(recommender, picker, {1: True, 2: True})
    question = session.next_question()
    assert question not in {1, 2}
    session.answer(question, True)
    assert session.next_question() is None


def test_ratings_the_model_does_not_know_do_not_count(recommender, picker):
    session = start(recommender, picker, {901: True, 902: True, 903: True})
    assert session.next_question() is not None


def test_watched_movies_are_never_recommended(recommender, picker):
    watched = {3, 4, 5, 6}
    session = start(recommender, picker, {1: True, 2: True, 11: False}, watched)
    recommended = set()
    while (pick := session.recommend()) is not None:
        recommended.add(pick.movie_id)
    assert recommended
    assert not recommended & (watched | {1, 2, 11})
