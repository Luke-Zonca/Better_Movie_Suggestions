import sqlite3
from contextlib import closing

import numpy as np
import pytest
from scipy import sparse

from recommender.als import AlsModel, train_als
from recommender.recommend import OK_WEIGHT, AlsRecommender, Answer, Recommender
from recommender.similarity import train


@pytest.fixture
def als(taste_db):
    with closing(sqlite3.connect(taste_db)) as conn:
        return train_als(conn, min_ratings=1, regularization=0.1, factors=4)


@pytest.fixture
def als_recommender(taste_db, als):
    with closing(sqlite3.connect(taste_db)) as conn:
        return AlsRecommender(conn, train(conn, min_ratings=1), als, min_ratings=1)


def test_new_user_scores_match_the_implicit_library():
    from implicit.als import AlternatingLeastSquares

    random = np.random.default_rng(0)
    likes = sparse.csr_matrix((random.random((60, 30)) < 0.2).astype("float32"))
    library = AlternatingLeastSquares(factors=8, alpha=5.0, regularization=0.1, random_state=0)
    library.fit(likes, show_progress=False)

    # In that library, a negative value is a movie the user rated but did not like.
    answers = np.zeros((1, 30), dtype="float32")
    answers[0, [1, 4]] = 1
    answers[0, 7] = -1
    expected = library.recalculate_user(0, sparse.csr_matrix(answers)) @ library.item_factors.T

    ours = AlsModel(np.arange(30), library.item_factors, alpha=5.0, regularization=0.1)
    scores = ours.contributions(liked=[1, 4], disliked=[7]).sum(axis=0)
    np.testing.assert_allclose(scores, expected, atol=1e-5)


def test_recommends_what_similar_people_liked(als_recommender):
    picks = als_recommender.recommend({1: True, 2: True}, limit=5)
    assert {pick.movie_id for pick in picks} <= set(range(3, 9))
    assert set(picks[0].because_of) <= {1, 2}
    assert picks[0].because_of


def test_no_likes_fall_back_to_the_baseline(als_recommender):
    (pick,) = als_recommender.recommend({1: False})
    assert pick.because_of == ()


def test_models_trained_on_different_movies_are_refused(taste_db, als):
    other = AlsModel(als.movie_ids + 1, als.factors, als.alpha, als.regularization)
    with closing(sqlite3.connect(taste_db)) as conn:
        with pytest.raises(ValueError, match="different movies"):
            AlsRecommender(conn, train(conn, min_ratings=1), other)


def test_save_and_load(als, tmp_path):
    path = tmp_path / "als.npz"
    als.save(path)
    loaded = AlsModel.load(path)
    np.testing.assert_allclose(loaded.contributions([0], [9]), als.contributions([0], [9]))


def test_ok_pulls_less_than_a_like(als):
    ok, full = (als.contributions([0], [], ok=[9], ok_weight=w) for w in (OK_WEIGHT, 1.0))
    np.testing.assert_allclose(ok[1], OK_WEIGHT * full[1])


@pytest.mark.parametrize("kind", [Recommender, AlsRecommender])
def test_ok_is_never_given_as_a_reason(taste_db, als, kind):
    with closing(sqlite3.connect(taste_db)) as conn:
        model = train(conn, min_ratings=1)
        models = (model, als) if kind is AlsRecommender else (model,)
        recommender = kind(conn, *models, min_ratings=1)
    picks = recommender.recommend({1: Answer.LIKED, 2: Answer.OK}, limit=5)
    assert picks and all(pick.because_of in [(1,), ()] for pick in picks)
    assert 2 not in {pick.movie_id for pick in picks}


def test_famous_movies_get_less_credit_after_a_short_quiz_only(als_recommender):
    famous, others = als_recommender.positions([5]), als_recommender.positions([6, 7])
    before, _ = als_recommender._score([0, 1], [], [], None)
    long_before, _ = als_recommender._score([0] * 500, [], [], None)
    als_recommender._num_ratings[famous] *= 1000
    after, _ = als_recommender._score([0, 1], [], [], None)
    long_after, _ = als_recommender._score([0] * 500, [], [], None)

    assert after[famous] < before[famous] / 2
    np.testing.assert_allclose(after[others], before[others])
    np.testing.assert_allclose(long_after[famous], long_before[famous], rtol=0.03)
