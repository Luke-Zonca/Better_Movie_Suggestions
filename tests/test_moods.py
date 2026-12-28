import numpy as np
import pytest

from recommender.recommend import MOODS


@pytest.mark.parametrize(
    ("genres", "expected"),
    [
        ({"Comedy"}, {"Something light"}),
        ({"Comedy", "Crime", "Drama", "Thriller"}, set()),  # Pulp Fiction
        ({"Drama", "Romance"}, {"Something moving"}),
        ({"Horror", "Sci-Fi"}, {"Something intense"}),
        ({"Adventure", "Animation", "Fantasy"}, {"Something light", "An adventure"}),
        (set(), set()),
    ],
)
def test_which_moods_a_movie_fits(genres, expected):
    assert {name for name, mood in MOODS.items() if mood.fits(genres)} == expected


def test_picks_and_questions_stay_in_the_mood(recommender, picker):
    romance = set(range(11, 19))
    liked = {1: True, 2: True}
    picks = recommender.recommend(liked, "Something light", limit=5)
    assert picks and {pick.movie_id for pick in picks} <= romance
    assert picker.pick(np.random.default_rng(0), "Something light") in romance
