import pytest

from recommender.recommend import popular_movies


def ids(movies):
    return [movie.movie_id for movie in movies]


def test_score_matches_hand_calculation(conn):
    # Overall mean is 25 / 6. Toy Story: (14 + 6 * 25 / 6) / (3 + 6) = 39 / 9
    best = popular_movies(conn, genre="Animation", min_ratings=1, prior_weight=6)[0]
    assert best.num_ratings == 3
    assert best.avg_rating == pytest.approx(14 / 3)
    assert best.score == pytest.approx(39 / 9)


def test_prior_stops_a_single_perfect_rating_from_winning(conn):
    by_plain_average = popular_movies(conn, min_ratings=1, prior_weight=0)
    by_score = popular_movies(conn, min_ratings=1, prior_weight=10)
    assert ids(by_plain_average) == [3, 1, 2]
    assert ids(by_score) == [1, 3, 2]


def test_minimum_number_of_ratings(conn):
    assert ids(popular_movies(conn, min_ratings=2)) == [1, 2]


def test_genre_filter(conn):
    assert ids(popular_movies(conn, genre="Comedy", min_ratings=1)) == [1, 3]


def test_excluded_movies_are_replaced_by_the_next_best(conn):
    movies = popular_movies(conn, limit=1, exclude=[1], min_ratings=2)
    assert ids(movies) == [2]


def test_unknown_genre_is_an_error(conn):
    with pytest.raises(ValueError, match="unknown genre"):
        popular_movies(conn, genre="Comedyy")


ACTION = set(range(1, 9))
ROMANCE = set(range(11, 19))


def test_recommends_what_similar_people_liked(recommender):
    picks = recommender.recommend({1: True, 2: True, 11: False}, limit=5)
    assert {pick.movie_id for pick in picks} <= ACTION - {1, 2}
    assert set(picks[0].because_of) == {1, 2}


def test_never_recommends_answered_or_excluded_movies(recommender):
    picks = recommender.recommend({1: True}, limit=50, exclude={2, 3})
    assert ids(picks)
    assert not {1, 2, 3} & set(ids(picks))


def test_dislikes_alone_fall_back_to_the_baseline(recommender):
    picks = recommender.recommend({1: False}, limit=3)
    assert len(picks) == 3
    assert all(pick.because_of == () for pick in picks)


def test_too_few_candidates_in_genre_fall_back_to_the_baseline(recommender):
    # Someone who likes action has no personalised romance candidates.
    picks = recommender.recommend({1: True}, genre="Romance", limit=3)
    assert set(ids(picks)) <= ROMANCE
    assert all(pick.because_of == () for pick in picks)


def test_recommending_in_an_unknown_genre_is_an_error(recommender):
    with pytest.raises(ValueError, match="unknown genre"):
        recommender.recommend({1: True}, genre="Nope")
