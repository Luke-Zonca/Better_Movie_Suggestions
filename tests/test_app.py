"""Click through the web app without a browser."""

import dataclasses
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import recommender
from recommender import datasets, quiz
from recommender.credits import Credits
from recommender.details import Details, DetailsFinder, Service
from recommender.memory import Memory
from recommender.quiz import load_engine
from recommender.recommend import Answer

APP = str(Path(__file__).parent.parent / "app.py")

# Tell the app its code is current, or it would load it again without our test data.
SOURCE = Path(recommender.__file__).parent
recommender.loaded_version = max(path.stat().st_mtime for path in SOURCE.glob("*.py"))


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
    for setting in ("APP_DATABASE", "FEEDBACK_DATABASE", "STREAMING_API_KEY"):
        monkeypatch.delenv(setting, raising=False)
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
    first = app.header[0].value

    click(app, "Yes, I've seen it")
    click(app, "It was OK")
    assert app.header[0].value != first

    click(app, "No, I'll watch it")
    assert app.success[0].value == "Enjoy the movie!"
    click(app, "Start over")
    assert app.title[0].value == "One movie. Picked for you."


def test_running_out_of_movies(app):
    app.selectbox[0].select("Romance").run()
    click(app, "Find my movie")
    for _ in range(3):
        click(app, "👍 Liked it")
    captions = []
    for _ in range(13):  # sixteen movies, minus the three in the quiz
        captions.append(app.caption[0].value)
        click(app, "Yes, I've seen it")
        click(app, "👍 Liked it")
    # All five romance movies come first, then the app branches out by itself.
    assert captions[:5] == ["Tonight, watch"] * 5
    assert captions[5].startswith("Something different")
    assert app.header[0].value == "No more suggestions"


def test_titles_are_not_read_as_formatting(app):
    app.selectbox[0].select("Action").run()
    click(app, "Find my movie")
    shown = []
    while any(button.label == "Haven't seen it" for button in app.button):
        shown.append(app.subheader[0].value)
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


def reach_a_pick(app):
    click(app, "Find my movie")
    click(app, "Surprise me")
    for _ in range(3):
        click(app, "👍 Liked it")


def test_back_returns_to_the_movie_and_changes_the_answer(app):
    click(app, "Find my movie")
    click(app, "Surprise me")
    first = app.subheader[0].value
    click(app, "Didn't like it")
    second = app.subheader[0].value
    click(app, "← Back")
    assert app.subheader[0].value == first

    click(app, "👍 Liked it")
    assert app.subheader[0].value == second  # the same movie, not a new one
    assert list(app.session_state.session.profile.values()) == [Answer.LIKED]


def test_back_all_the_way_to_the_start(app):
    reach_a_pick(app)
    click(app, "No, I'll watch it")
    for _ in range(6):
        click(app, "← Back")
    assert app.title[0].value == "One movie. Picked for you."
    assert not [button for button in app.button if "Back" in button.label]


def test_turning_down_a_pick_leaves_taste_alone(app):
    reach_a_pick(app)
    first, profile = app.header[0].value, dict(app.session_state.session.profile)
    click(app, "I don't want to")
    assert app.header[0].value != first
    assert app.session_state.session.profile == profile


def test_nothing_is_remembered_unless_asked(app):
    reach_a_pick(app)
    click(app, "No, I'll watch it")
    assert "memory" not in app.session_state


def test_remembering_and_following_up(app):
    reach_a_pick(app)
    pick = app.header[0].value
    click(app, "No, I'll watch it")
    app.toggle[0].set_value(True).run()
    assert len(app.session_state.memory.answers) == 4  # three ratings and the pick
    click(app, "Start over")

    assert pick in app.markdown[0].value
    click(app, "👍 Liked it")
    assert app.session_state.memory.pending is None
    click(app, "Find my movie")
    click(app, "Surprise me")
    assert app.header[0].value != pick  # straight to a pick, with no questions
    assert len(app.session_state.session.profile) == 4


def test_not_watched_yet_is_asked_again_next_visit(app):
    app.session_state.memory = Memory({1: Answer.LIKED, 2: None}, pending=2)
    app.run()
    click(app, "Haven't watched it yet")
    assert app.session_state.memory.pending == 2
    assert not [button for button in app.button if "yet" in button.label]


def test_going_back_cancels_the_follow_up(app):
    app.session_state.memory = Memory()
    app.run()
    reach_a_pick(app)
    click(app, "No, I'll watch it")
    assert app.session_state.memory.pending is not None
    click(app, "← Back")
    assert app.session_state.memory.pending is None


def test_forget_me(app):
    app.session_state.memory = Memory({1: Answer.LIKED})
    app.run()
    click(app, "Forget me")
    assert app.session_state.memory is None
    assert not [button for button in app.button if button.label == "Forget me"]


def test_questionnaire_is_saved_once(app, monkeypatch, tmp_path):
    path = tmp_path / "feedback.db"
    monkeypatch.setenv("FEEDBACK_DATABASE", str(path))
    reach_a_pick(app)
    click(app, "No, I'll watch it")
    app.radio[0].set_value("Yes")
    app.radio[1].set_value(4)
    click(app, "Send")
    assert not [button for button in app.button if button.label == "Send"]
    with closing(sqlite3.connect(path)) as conn:
        saved = dict(conn.execute("SELECT question, answer FROM feedback"))
    assert saved == {"heard of it": "Yes", "likely to watch": "4"}


def test_failing_questionnaire_does_not_break_the_app(app, monkeypatch):
    monkeypatch.setenv("FEEDBACK_DATABASE", "/no/such/folder/feedback.db")
    reach_a_pick(app)
    click(app, "No, I'll watch it")
    app.radio[0].set_value("Yes")
    click(app, "Send")
    assert "could not be sent" in app.warning[0].value


def accept_a_pick(app):
    reach_a_pick(app)
    click(app, "No, I'll watch it")


def switch(app, label, on):
    (toggle,) = [toggle for toggle in app.toggle if label in toggle.label]
    toggle.set_value(on).run()
    assert not app.exception


def links(app):
    return {link.proto.label: link.proto.url for link in app.get("link_button")}


def shared_ratings(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT contributor, answer FROM shared_ratings").fetchall()


def test_sharing_is_optional_and_can_be_undone(app, monkeypatch, tmp_path):
    path = tmp_path / "app.db"
    monkeypatch.setenv("APP_DATABASE", str(path))
    accept_a_pick(app)
    assert not path.exists()

    switch(app, "Share my ratings", True)
    rows = shared_ratings(path)
    assert [answer for _, answer in rows] == ["liked"] * 3  # not the unseen pick
    switch(app, "Share my ratings", False)
    assert shared_ratings(path) == []
    assert app.session_state.contributor is None


def test_failing_to_stop_sharing_is_not_hidden(app, monkeypatch, tmp_path):
    monkeypatch.setenv("APP_DATABASE", str(tmp_path / "app.db"))
    accept_a_pick(app)
    switch(app, "Share my ratings", True)
    monkeypatch.setenv("APP_DATABASE", "/no/such/folder/app.db")
    switch(app, "Share my ratings", False)
    assert "did not work" in app.warning[0].value
    assert app.session_state.contributor
    assert [toggle.value for toggle in app.toggle if "Share" in toggle.label] == [True]


def test_forget_me_deletes_shared_ratings(app, monkeypatch, tmp_path):
    path = tmp_path / "app.db"
    monkeypatch.setenv("APP_DATABASE", str(path))
    accept_a_pick(app)
    switch(app, "Remember", True)
    switch(app, "Share my ratings", True)
    code = app.session_state.contributor
    assert app.session_state.memory.contributor == code
    click(app, "Start over")
    click(app, "Forget me")
    assert shared_ratings(path) == []
    assert app.session_state.memory is None


def test_credits_and_fallback_links_need_no_key(app, engine):
    engine.credits.update({id_: Credits("A *Star*", "Bo Li, Cy Do") for id_ in engine.titles})
    reach_a_pick(app)
    captions = [caption.value for caption in app.caption]
    assert "With Bo Li, Cy Do" in captions
    assert r"Directed by A \*Star\*" in captions
    assert links(app)["Where to watch"].startswith("https://www.justwatch.com/us/search?q=")


def test_poster_plot_and_services_are_shown(app, monkeypatch):
    monkeypatch.setenv("STREAMING_API_KEY", "test")
    details = Details(
        "2026-01-01",
        poster="https://example.com/poster.jpg",
        plot="A *robot* learns to love.",
        included=(Service("Netflix", "https://example.com/netflix"),),
        paid=(Service("Apple TV", "https://example.com/apple"),),
    )
    monkeypatch.setattr(DetailsFinder, "find", lambda self, imdb_id, streaming=False: details)
    st.cache_resource.clear()
    app.run()
    reach_a_pick(app)
    shown = []
    monkeypatch.setattr(st, "image", lambda url, **options: shown.append(url))
    app.run()
    assert shown == ["https://example.com/poster.jpg"]
    assert r"A \*robot\* learns to love." in [text.value for text in app.markdown]
    assert links(app)["Netflix"] == "https://example.com/netflix"
    assert "Apple TV" not in links(app)  # no need to pay when it is included somewhere
    assert "Movie of the Night" in app.caption[-1].value


@pytest.mark.parametrize("package_dropped", [False, True])
def test_new_files_replace_old_code_in_memory(package_dropped):
    """The live site once broke because it mixed new files with old code in memory."""
    script = f"""
import sys
import recommender.series
del recommender.series.secure_context  # as if this older version were still loaded
if {package_dropped}:
    del sys.modules["recommender"]
from streamlit.testing.v1 import AppTest
app = AppTest.from_file("app.py", default_timeout=60).run()
assert not app.exception, app.exception[0].message
"""
    root = Path(__file__).parent.parent
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
