import sqlite3
from contextlib import closing

import numpy as np
import pytest

from recommender.similarity import ItemModel, train


@pytest.fixture
def taste_conn(taste_db):
    with closing(sqlite3.connect(taste_db)) as connection:
        yield connection


def similarity(model, a, b):
    ids = model.movie_ids.tolist()
    return model.neighbors.toarray()[ids.index(a), ids.index(b)]


def test_movies_liked_by_the_same_people_are_similar(taste_conn):
    model = train(taste_conn, min_ratings=1, shrinkage=0)
    assert similarity(model, 1, 2) > 0.9
    assert similarity(model, 1, 11) == 0  # opposite tastes: not a neighbor


def test_shrinkage_matches_hand_calculation(taste_conn):
    plain = train(taste_conn, min_ratings=1, shrinkage=0)
    shrunk = train(taste_conn, min_ratings=1, shrinkage=8)
    # Movies 1 and 2 were both rated by all 8 users: 8 / (8 + 8) = one half.
    assert similarity(shrunk, 1, 2) == pytest.approx(similarity(plain, 1, 2) / 2)


def test_a_movie_is_never_its_own_neighbor(taste_conn):
    model = train(taste_conn, min_ratings=1)
    assert not model.neighbors.diagonal().any()


def test_only_the_top_neighbors_are_kept(taste_conn):
    model = train(taste_conn, min_ratings=1, num_neighbors=2)
    assert (model.neighbors.toarray() > 0).sum(axis=1).max() == 2


def test_blocks_do_not_change_the_result(taste_conn, monkeypatch):
    whole = train(taste_conn, min_ratings=1)
    monkeypatch.setattr("recommender.similarity.BLOCK_SIZE", 5)
    in_blocks = train(taste_conn, min_ratings=1)
    np.testing.assert_allclose(whole.neighbors.toarray(), in_blocks.neighbors.toarray())


def test_save_and_load(taste_conn, tmp_path):
    model = train(taste_conn, min_ratings=1)
    path = tmp_path / "models" / "model.npz"
    model.save(path)
    loaded = ItemModel.load(path)
    np.testing.assert_array_equal(loaded.movie_ids, model.movie_ids)
    np.testing.assert_array_equal(loaded.neighbors.toarray(), model.neighbors.toarray())
