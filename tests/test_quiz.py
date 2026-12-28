import numpy as np
import pytest

from recommender.quiz import MAX_QUESTIONS, QuizSession, play
from recommender.recommend import Answer


@pytest.fixture
def session(recommender, picker):
    return QuizSession(recommender, picker, rng=np.random.default_rng(0))


def answer_all(session, answers):
    """Answer questions in order until the quiz ends; return the movies asked."""
    asked = []
    for liked in answers:
        movie_id = session.next_question()
        if movie_id is None:
            break
        asked.append(movie_id)
        session.answer(movie_id, liked)
    return asked


def test_stops_after_three_answers_with_a_like(session):
    assert len(answer_all(session, [True, False, False, True])) == 3
    assert session.next_question() is None


def test_keeps_going_until_there_is_a_like(session):
    assert len(answer_all(session, [False, False, False, False, True, True])) == 5


def test_not_seen_does_not_count_as_an_answer(session):
    assert len(answer_all(session, [None, None, True, True, True, True])) == 5
    assert len(session.profile) == 3


def test_question_cap_then_baseline(session):
    assert len(answer_all(session, [None] * 20)) == MAX_QUESTIONS
    assert session.recommend().because_of == ()


def test_no_movie_is_ever_shown_twice(session):
    shown = answer_all(session, [True, None, False, True])
    while (pick := session.recommend()) is not None:
        shown.append(pick.movie_id)
        session.answer(pick.movie_id, True)
    assert len(shown) == len(set(shown))


def test_seen_recommendation_joins_the_profile(session):
    answer_all(session, [True, True, True])
    pick = session.recommend()
    session.answer(pick.movie_id, False)
    assert session.profile[pick.movie_id] == Answer.DISLIKED


def test_genre_limits_questions_and_recommendations(recommender, picker):
    session = QuizSession(recommender, picker, "Romance", np.random.default_rng(0))
    shown = answer_all(session, [True, True, True]) + [session.recommend().movie_id]
    assert all(11 <= movie_id <= 18 for movie_id in shown)


def test_answering_a_movie_that_was_not_shown_is_an_error(session):
    with pytest.raises(ValueError, match="not been shown"):
        session.answer(1, True)


def test_play_runs_the_whole_loop(session, monkeypatch, capsys):
    # Three likes, then: seen it, liked it, and not seen the next one.
    replies = iter(["y", "maybe", "y", "y", "y", "y", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    titles = {movie_id: f"Movie {movie_id}" for movie_id in range(1, 19)}
    play(session, titles)
    output = capsys.readouterr().out
    assert "Please type one of" in output
    assert output.count("Watch this") == 2
    assert "Enjoy!" in output


def test_ok_answers_count_but_a_like_is_still_needed(session):
    answer_all(session, [Answer.OK, Answer.OK, Answer.OK])
    assert not session.quiz_finished
    session.answer(session.next_question(), Answer.LIKED)
    assert session.quiz_finished
