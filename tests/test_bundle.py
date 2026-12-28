import dataclasses
import sqlite3
from contextlib import closing

import pytest

from recommender import bundle
from recommender import datasets
from recommender.als import train_als
from recommender.bundle import build_bundle, fetch_bundle
from recommender.quiz import load_engine
from recommender.similarity import train


def dataset_in(folder, db_path=None):
    return dataclasses.replace(
        datasets.FULL,
        db_path=db_path or folder / "movies.db",
        item_model_path=folder / "item.npz",
        als_model_path=folder / "als.npz",
        min_ratings=1,
    )


@pytest.fixture
def trained(taste_db, tmp_path):
    dataset = dataset_in(tmp_path, taste_db)
    with closing(sqlite3.connect(taste_db)) as conn:
        train(conn, min_ratings=1).save(dataset.item_model_path)
        train_als(conn, 1, regularization=0.1, factors=4).save(dataset.als_model_path)
    return dataset


def test_a_fetched_bundle_recommends_the_same_movies(trained, tmp_path):
    bundle = tmp_path / "bundle.zip"
    digest = build_bundle(trained, bundle)
    server = dataset_in(tmp_path / "server")
    fetch_bundle(bundle.as_uri(), digest, server)

    with closing(sqlite3.connect(server.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM ratings").fetchone() == (0,)
    likes = {1: True, 2: True}
    assert load_engine(server).recommender.recommend(likes, limit=5) == load_engine(
        trained
    ).recommender.recommend(likes, limit=5)


def test_a_changed_bundle_is_refused(trained, tmp_path):
    bundle = tmp_path / "bundle.zip"
    build_bundle(trained, bundle)
    server = dataset_in(tmp_path / "server")
    with pytest.raises(ValueError, match="does not match"):
        fetch_bundle(bundle.as_uri(), "0" * 64, server)
    assert not server.db_path.exists()


def test_a_new_bundle_replaces_the_old_one(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    fetched = []
    monkeypatch.setattr(bundle, "fetch_bundle", lambda url, hash_: fetched.append(hash_))
    monkeypatch.setenv(bundle.URL_SETTING, "https://example.com/bundle.zip")
    for hash_ in ("one", "one", "two"):
        monkeypatch.setenv(bundle.HASH_SETTING, hash_)
        bundle.fetch_if_configured()
    assert fetched == ["one", "two"]
