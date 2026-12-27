import sqlite3

import pytest

from recommender.load_data import build_database, count_rows, split_title


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Toy Story (1995)", ("Toy Story", 1995)),
        ("Matrix, The (1999)", ("Matrix, The", 1999)),
        ("Assembly (Ji jie hao) (2007) ", ("Assembly (Ji jie hao)", 2007)),
        ("Some Series (2006–2007)", ("Some Series", 2006)),
        ("2001: A Space Odyssey (1968)", ("2001: A Space Odyssey", 1968)),
        ("Babylon 5", ("Babylon 5", None)),
    ],
)
def test_split_title(raw, expected):
    assert split_title(raw) == expected


def test_all_rows_are_loaded(db_path):
    assert count_rows(db_path) == {
        "movies": 4,
        "genres": 4,
        "movie_genres": 5,
        "ratings": 6,
    }


def test_ids_keep_leading_zeros_and_missing_values(conn):
    rows = conn.execute("SELECT imdb_id, tmdb_id FROM movies ORDER BY movie_id")
    assert rows.fetchall()[:3] == [("0114709", 862), ("0133093", 603), ("0000003", None)]


def test_no_genres_listed_is_not_a_genre(conn):
    names = [name for (name,) in conn.execute("SELECT name FROM genres ORDER BY name")]
    assert names == ["Action", "Animation", "Comedy", "Sci-Fi"]


def test_stats_match_hand_calculation(conn):
    # Toy Story was rated 5, 5 and 4: mean 14/3, variance 2/9.
    row = conn.execute("SELECT * FROM movie_stats WHERE movie_id = 1").fetchone()
    assert row == pytest.approx((1, 3, 14 / 3, 2 / 9))


def test_rebuilding_replaces_instead_of_duplicating(data_dir, db_path):
    before = count_rows(db_path)
    build_database(data_dir, db_path)
    assert count_rows(db_path) == before


def test_failed_load_keeps_the_old_database(data_dir, db_path):
    before = count_rows(db_path)
    with (data_dir / "ratings.csv").open("a") as file:
        file.write("1,999,4.0,1\n")  # movie 999 does not exist

    with pytest.raises(sqlite3.IntegrityError):
        build_database(data_dir, db_path)

    assert count_rows(db_path) == before
    assert not list(db_path.parent.glob("*.tmp"))
