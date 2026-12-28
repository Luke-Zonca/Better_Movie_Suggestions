"""Click through the web app without a browser."""

import dataclasses
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from recommender import datasets, quiz
from recommender.quiz import load_engine

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def engine(taste_db, recommender, tmp_path):
    """A real engine, loaded from files the way the app does it."""
    model_path = tmp_path / "item.npz"
    recommender.model.save(model_path)
    dataset = dataclasses.replace(
        datasets.SMALL, db_path=taste_db, item_model_path=model_path, min_ratings=1
    )
    engine = load_engine(dataset)
    engine.titles[1] = "M*A*S*H (1970)"
    return engine


@pytest.fixture
def app(engine, monkeypatch):
    monkeypatch.setattr(datasets, "best_available", lambda: datasets.SMALL)
    monkeypatch.setattr(quiz, "load_engine", lambda dataset: engine)
    st.cache_resource.clear()
    yield AppTest.from_file(APP).run()
    st.cache_resource.clear()


def click(app, label):
    (button,) = [button for button in app.button if label in button.label]
    button.click().run()
    assert not app.exception


def test_whole_loop(app):
    click(app, "Find my movie")
    click(app, "Surprise me")
    for _ in range(3):
        click(app, "👍 Liked it")
    first = app.title[0].value

    click(app, "Yes, I've seen it")
    click(app, "It was OK")
    assert app.title[0].value != first

    click(app, "No, I'll watch it")
    assert app.success[0].value == "Enjoy the movie!"
    click(app, "Start over")
    assert app.title[0].value == "One movie. Picked for you."


def test_running_out_of_movies(app):
    app.selectbox[0].select("Romance").run()
    click(app, "Find my movie")
    for _ in range(3):
        click(app, "👍 Liked it")
    for _ in range(5):  # eight romance movies, minus the three in the quiz
        click(app, "Yes, I've seen it")
        click(app, "👍 Liked it")
    assert app.header[0].value == "No more suggestions"


def test_titles_are_not_read_as_formatting(app):
    app.selectbox[0].select("Action").run()
    click(app, "Find my movie")
    shown = []
    while any(button.label == "Haven't seen it" for button in app.button):
        shown.append(app.header[0].value)
        click(app, "Haven't seen it")
    assert r"M\*A\*S\*H (1970)" in shown


def test_missing_model_is_explained(monkeypatch):
    monkeypatch.setattr(datasets, "best_available", lambda: None)
    st.cache_resource.clear()
    app = AppTest.from_file(APP).run()
    assert "README" in app.error[0].value


def test_switching_mood_keeps_the_answers(app, engine):
    click(app, "Find my movie")
    click(app, "Something light")
    for _ in range(3):
        click(app, "👍 Liked it")
    click(app, "Try a different mood")
    assert "Something light" not in [button.label for button in app.button]

    click(app, "Surprise me")
    assert len(app.session_state.session.profile) == 3
    assert app.session_state.session.genre is None
    assert app.session_state.stage == "pick"  # straight to a new movie, no new quiz


def test_picking_a_genre_skips_the_mood_question(app):
    app.selectbox[0].select("Romance").run()
    click(app, "Find my movie")
    assert app.session_state.stage == "quiz"
