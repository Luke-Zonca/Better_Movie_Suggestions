import sqlite3
from contextlib import closing

import numpy as np
import pytest

from recommender.evaluate import (
    Case,
    copy_without_users,
    evaluate,
    make_cases,
    make_upload_cases,
    ndcg,
    split_users,
)


@pytest.fixture
def taste_conn(taste_db):
    with closing(sqlite3.connect(taste_db)) as connection:
        yield connection


def test_split_is_by_user_and_repeatable(taste_conn):
    train_users, test_users = split_users(taste_conn, 2)
    assert sorted(train_users + test_users) == list(range(1, 9))
    assert split_users(taste_conn, 2) == (train_users, test_users)


def test_copy_removes_test_users_and_leaves_the_original(taste_conn):
    count = "SELECT COUNT(*) FROM ratings WHERE user_id = 3"
    with closing(copy_without_users(taste_conn, [3])) as copy:
        assert copy.execute(count).fetchone() == (0,)
    assert taste_conn.execute(count).fetchone() == (16,)


def test_targets_never_include_revealed_movies(taste_conn, picker):
    cases = make_cases(taste_conn, [1, 5], picker, trials=2)
    assert len(cases) == 4
    for case in cases:
        assert not case.targets & {movie_id for movie_id, _ in case.answers}


def test_upload_reveals_half_and_hides_the_rest(taste_conn):
    cases = make_upload_cases(taste_conn, [1, 5], trials=2)
    assert len(cases) == 4
    for case in cases:
        uploaded = {movie_id for movie_id, _ in case.answers}
        assert len(uploaded) == 8
        assert not case.targets & uploaded


def test_upload_targets_stay_in_the_chosen_genre(taste_conn):
    (case,) = make_upload_cases(taste_conn, [1], genre="Action", trials=1)
    assert all(movie_id <= 8 for movie_id in case.targets)
    assert any(movie_id >= 11 for movie_id, _ in case.answers)


def test_ndcg():
    assert ndcg([1, 2], frozenset({1, 2})) == pytest.approx(1)
    assert ndcg([9, 1], frozenset({1})) == pytest.approx(1 / np.log2(3))
    assert ndcg([8, 9], frozenset({1})) == 0


def test_metrics_weight_users_equally_and_hide_later_answers():
    seen_profiles = []

    def ranker(profile, skip):
        seen_profiles.append((profile, skip))
        return [7, 8]

    answers = ((1, True), (2, False))
    hit, miss = frozenset({7}), frozenset({99})
    cases = [Case(1, answers, hit), Case(1, answers, hit), Case(2, answers, miss)]
    per_user, recommended = evaluate(ranker, cases, num_answers=1)

    assert per_user["Hit@1"].mean() == pytest.approx(0.5)
    assert recommended == {7, 8}
    assert seen_profiles[0] == ({1: True}, {1, 2})
