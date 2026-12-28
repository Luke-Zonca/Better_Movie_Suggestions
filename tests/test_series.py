"""Series rules, using movies 1 to 4 as one action series and 11 to 13 as a romance one."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest

from recommender.quiz import PICKS_BEFORE_BRANCHING, QuizSession
from recommender.recommend import Answer, Recommendation
from recommender.series import (
    FIRST_NEW_ID,
    SeriesFilm,
    SeriesGuide,
    is_real_series,
    store_series,
)

NEW = FIRST_NEW_ID + 77
FILM_SERIES = {"film series"}


def film(movie_id, series_id, released):
    return SeriesFilm(movie_id, f"{movie_id:07}", series_id, released)


@pytest.fixture
def guide(taste_db):
    films = [
        *(film(id_, 500, f"200{id_}-01-01") for id_ in range(1, 5)),
        SeriesFilm(77, "9999999", 500, "2024-05-01"),  # a well-known new sequel
        SeriesFilm(78, "9999998", 500, "2024-06-01"),  # an obscure one
        SeriesFilm(79, "9999997", 500, "2024-07-01"),  # a short
        SeriesFilm(80, "9999996", 500, "2031-01-01"),  # not released yet
        *(film(id_, 600, f"20{id_}-01-01") for id_ in range(11, 14)),
        film(1, 700, "2001-01-01"),  # everything by one studio
        film(5, 700, "2005-01-01"),
    ]
    series = {
        500: ("Robots", FILM_SERIES, 20),
        600: ("Paris", FILM_SERIES, 20),
        700: ("Big Studio feature films", FILM_SERIES, 20),
    }
    details = {
        77: ("Robots 5", {"film"}, 40),
        78: ("Robots 6", {"film"}, 2),
        79: ("Robots Short", {"short film"}, 40),
        80: ("Robots 7", {"film"}, 40),
    }
    with closing(sqlite3.connect(taste_db)) as conn:
        for _ in range(2):  # loading twice must not duplicate anything
            store_series(conn, films, series, details, min_ratings=1, today="2026-01-01")
        assert conn.execute(
            "SELECT title, year FROM movies WHERE movie_id >= ?", (FIRST_NEW_ID,)
        ).fetchall() == [("Robots 5", 2024)]
        return SeriesGuide(conn)


@pytest.fixture
def session(recommender, picker, guide):
    return QuizSession(recommender, picker, rng=np.random.default_rng(0), series=guide)


def say(session, **answers):
    for name, answer in answers.items():
        movie_id = int(name[1:])
        session.shown.add(movie_id)
        session.answer(movie_id, answer)


def picks_until_empty(session):
    picks = []
    while (pick := session.recommend()) is not None:
        picks.append(pick)
    return picks


def test_loading(guide):
    assert dict(guide.order) == {500: [1, 2, 3, 4, NEW], 600: [11, 12, 13]}


@pytest.mark.parametrize(
    ("name", "kinds", "expected"),
    [
        ("Toy Story", FILM_SERIES, True),
        ("Batman in film", FILM_SERIES, False),
        ("The Infinity Saga", FILM_SERIES, False),
        ("Doctor Who", {"television series"}, False),
    ],
)
def test_is_real_series(name, kinds, expected):
    assert is_real_series(name, kinds) == expected


def test_rest_of_a_disliked_series_is_not_recommended(session):
    say(session, m2=Answer.DISLIKED, m5=Answer.LIKED)
    assert not {pick.movie_id for pick in picks_until_empty(session)} & {1, 3, 4, NEW}


def test_one_dislike_does_not_outweigh_likes(session):
    say(session, m1=Answer.LIKED, m2=Answer.LIKED, m3=Answer.DISLIKED)
    assert 4 in {pick.movie_id for pick in picks_until_empty(session)}


def test_ok_does_not_rule_out_a_series(guide):
    assert guide.to_avoid({1: Answer.OK}, unseen=()) == set()


def test_no_sequels_to_a_movie_they_have_not_seen(session):
    say(session, m2=None, m5=Answer.LIKED)
    shown = {pick.movie_id for pick in picks_until_empty(session)}
    assert 1 in shown
    assert not shown & {3, 4, NEW}


def test_does_not_skip_ahead(session, monkeypatch):
    say(session, m1=Answer.LIKED)
    model_pick = [Recommendation(4, (1,))]
    monkeypatch.setattr(session.recommender, "recommend", lambda *a, **k: model_pick)
    pick = session.recommend()
    assert (pick.movie_id, pick.next_in_series) == (2, True)


def test_an_earlier_movie_is_left_alone(session, monkeypatch):
    say(session, m3=Answer.LIKED)
    model_pick = [Recommendation(1, (3,))]
    monkeypatch.setattr(session.recommender, "recommend", lambda *a, **k: model_pick)
    assert session.recommend() == model_pick[0]


def test_new_sequel_comes_second(session):
    say(session, m4=Answer.LIKED)
    assert session.recommend().movie_id != NEW
    assert session.recommend() == Recommendation(NEW, (4,), next_in_series=True)
    session.answer(NEW, Answer.LIKED)  # the model does not know it, and must not mind
    assert session.recommend() is not None


def test_new_sequel_respects_the_genre(session):
    session.change_genre("Romance")
    say(session, m4=Answer.LIKED)
    picks = [session.recommend() for _ in range(PICKS_BEFORE_BRANCHING)]
    assert NEW not in {pick.movie_id for pick in picks}


def test_branches_out_every_other_pick(session):
    session.series = SeriesGuide()
    session.change_genre("Action")
    say(session, m1=Answer.LIKED)
    picks = [session.recommend() for _ in range(8)]
    assert [pick.branched_out for pick in picks] == [False] * 5 + [True, False, True]


def test_works_without_series_tables(taste_db):
    with closing(sqlite3.connect(taste_db)) as conn:
        guide = SeriesGuide(conn)
    assert guide.to_avoid({1: Answer.DISLIKED}, unseen={2}) == set()
    assert guide.next_after(1, seen=()) is None


def test_saved_answers_shorten_the_quiz(recommender, picker):
    saved = {1: Answer.LIKED, 2: Answer.LIKED, 3: Answer.OK, 4: None}
    session = QuizSession(recommender, picker, saved=saved)
    assert session.next_question() is None
    assert not {pick.movie_id for pick in picks_until_empty(session)} & set(saved)


def test_copy_is_separate(session):
    say(session, m1=Answer.LIKED)
    twin = session.copy()
    say(session, m2=Answer.DISLIKED)
    assert (twin.profile, twin.entered) == ({1: Answer.LIKED}, {1: Answer.LIKED})
    assert 2 not in twin.shown
