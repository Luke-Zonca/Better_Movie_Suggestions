"""The web app. All quiz and recommendation logic lives in src/recommender.

Usage:
    streamlit run app.py
"""

import os
import re
from collections.abc import Callable

import streamlit as st

from recommender.bundle import fetch_if_configured
from recommender.datasets import best_available
from recommender.letterboxd import ExportError, TasteProfile, build_profile, read_export
from recommender.quiz import ANSWERS_NEEDED, Engine, QuizSession, load_engine
from recommender.recommend import MOODS, Answer

NOT_SURE = "Not sure, help me choose"
SURPRISE = "Surprise me"
MAX_UNMATCHED_SHOWN = 50
TITLE_HEIGHT = 125  # pixels


@st.cache_resource(show_spinner="Loading the movie library...")
def get_engine() -> Engine | None:
    """Load the models once and share them between all visitors."""
    dataset = best_available()
    if dataset is None and fetch_if_configured():
        dataset = best_available()
    return load_engine(dataset) if dataset else None


# Streamlit reruns this whole file on every click. What must survive between clicks
# is kept in st.session_state, which is private to each visitor:
#   session   the QuizSession, once the user has picked a genre
#   question  the movie being asked about, or None when the quiz is over
#   pick      the current Recommendation, or None
#   mood      the MOODS name they chose, SURPRISE, or None if they picked a genre
#   taste     their Letterboxd profile, or None
#   stage     "mood", "quiz", "pick", "rate", "enjoy" or "empty"


def begin(engine: Engine, genre: str | None, taste: TasteProfile | None) -> None:
    """Start the quiz, or ask for a mood first if they did not pick a genre."""
    st.session_state.mood = None
    st.session_state.taste = taste
    if genre is None:
        st.session_state.session = None
        st.session_state.stage = "mood"
    else:
        st.session_state.session = engine.start(genre, taste)
        advance_quiz()


def choose_mood(engine: Engine, mood: str) -> None:
    """Start with a mood, or switch to it while keeping the answers so far."""
    genre = None if mood == SURPRISE else mood
    st.session_state.mood = mood
    if st.session_state.session is None:
        st.session_state.session = engine.start(genre, st.session_state.taste)
    else:
        st.session_state.session.genre = genre
    advance_quiz()


def advance_quiz() -> None:
    session: QuizSession = st.session_state.session
    st.session_state.question = session.next_question()
    if st.session_state.question is None:
        show_next_pick()
    else:
        st.session_state.stage = "quiz"


def show_next_pick() -> None:
    st.session_state.pick = st.session_state.session.recommend()
    st.session_state.stage = "pick" if st.session_state.pick else "empty"


def answer_question(answer: Answer | None) -> None:
    st.session_state.session.answer(st.session_state.question, answer)
    advance_quiz()


def rate_pick(answer: Answer) -> None:
    st.session_state.session.answer(st.session_state.pick.movie_id, answer)
    show_next_pick()


def go_to(stage: str) -> None:
    st.session_state.stage = stage


def start_over() -> None:
    for key in ("session", "question", "pick", "mood", "taste", "stage"):
        st.session_state.pop(key, None)


def read_upload(engine: Engine, upload) -> TasteProfile | None:
    """Turn an uploaded export into a taste profile, explaining any problem."""
    try:
        taste = build_profile(read_export(upload), engine.matcher)
    except ExportError as error:
        st.error(str(error))
        return None
    matched = taste.num_films - len(taste.unmatched)
    st.success(f"Matched {matched} of your {taste.num_films} films ({taste.match_rate:.0%}).")
    if taste.unmatched:
        with st.expander(f"{len(taste.unmatched)} films not found"):
            st.caption("Usually because they are newer than our data, which ends in 2023.")
            st.text("\n".join(str(film) for film in taste.unmatched[:MAX_UNMATCHED_SHOWN]))
            if len(taste.unmatched) > MAX_UNMATCHED_SHOWN:
                st.caption(f"...and {len(taste.unmatched) - MAX_UNMATCHED_SHOWN} more.")
    return taste


def title_of(engine: Engine, movie_id: int) -> str:
    """Return a title that Streamlit shows as is.

    Streamlit reads text as Markdown, so "M*A*S*H" would otherwise lose its stars.
    """
    return re.sub(r"([\\*_$\[\]`~:#<>])", r"\\\1", engine.titles[movie_id])


def show_welcome(engine: Engine) -> None:
    st.title("One movie. Picked for you.", anchor=False)
    st.write(
        f"Rate {ANSWERS_NEEDED} movies you have seen and get one recommendation, based on "
        "what people with similar taste also liked."
    )
    genre = st.selectbox("Which genre?", [NOT_SURE, *engine.recommender.genres])
    with st.expander("Have a Letterboxd account? Skip the questions"):
        upload = st.file_uploader(
            "Upload your export (Letterboxd: Settings, Data, Export your data)", type="zip"
        )
        st.caption("Your file is read in memory for this visit only. We never save it.")
        taste = read_upload(engine, upload) if upload else None
    st.button(
        "Find my movie",
        type="primary",
        width="stretch",
        on_click=begin,
        args=(engine, None if genre == NOT_SURE else genre, taste),
    )


def show_mood(engine: Engine) -> None:
    st.header("What sounds good tonight?", anchor=False)
    for mood in [*MOODS, SURPRISE]:
        if mood != st.session_state.mood:  # when switching, leave out the current one
            st.button(mood, width="stretch", on_click=choose_mood, args=(engine, mood))


def show_answer_buttons(on_click: Callable[[Answer], None]) -> None:
    choices = {
        "👍 Liked it": Answer.LIKED,
        "😐 It was OK": Answer.OK,
        "👎 Didn't like it": Answer.DISLIKED,
    }
    for column, (label, answer) in zip(st.columns(len(choices)), choices.items()):
        column.button(label, width="stretch", on_click=on_click, args=(answer,))


def show_quiz(engine: Engine) -> None:
    session: QuizSession = st.session_state.session
    answered = min(len(session.profile), ANSWERS_NEEDED)
    st.progress(answered / ANSWERS_NEEDED, text=f"{answered} of {ANSWERS_NEEDED} movies rated")
    st.caption("Have you seen this one?")
    # A fixed height keeps the buttons still when a long title takes two lines.
    with st.container(height=TITLE_HEIGHT, border=False):
        st.header(title_of(engine, st.session_state.question), anchor=False)

    show_answer_buttons(answer_question)
    st.button("Haven't seen it", width="stretch", on_click=answer_question, args=(None,))
    if answered == ANSWERS_NEEDED:
        st.caption("We need at least one movie you liked, so here is another.")


def show_movie(engine: Engine) -> None:
    pick = st.session_state.pick
    with st.container(border=True):
        mood = st.session_state.mood
        st.caption(f"{mood} for tonight" if mood in MOODS else "Tonight, watch")
        st.title(title_of(engine, pick.movie_id), anchor=False)
        if pick.because_of:
            reasons = " and ".join(f"**{title_of(engine, id_)}**" for id_ in pick.because_of)
            st.write(f"Because you liked {reasons}.")
        else:
            st.write("One of the best-loved movies of its kind.")
        if pick.movie_id in engine.imdb_ids:
            url = f"https://www.imdb.com/title/tt{engine.imdb_ids[pick.movie_id]}/"
            st.link_button("More on IMDb", url)


def show_pick(engine: Engine) -> None:
    show_movie(engine)
    st.write("Have you already seen it?")
    unseen, seen = st.columns(2)
    unseen.button(
        "No, I'll watch it", type="primary", width="stretch", on_click=go_to, args=("enjoy",)
    )
    seen.button("Yes, I've seen it", width="stretch", on_click=go_to, args=("rate",))
    if st.session_state.mood:
        st.button("Try a different mood", type="tertiary", on_click=go_to, args=("mood",))


def show_rate(engine: Engine) -> None:
    show_movie(engine)
    st.write("Did you like it? Your answer improves the next pick.")
    show_answer_buttons(rate_pick)


def show_enjoy(engine: Engine) -> None:
    show_movie(engine)
    st.success("Enjoy the movie!")
    survey = os.environ.get("FEEDBACK_URL")  # set only while a pilot is running
    if survey:
        st.link_button("Tell us what you think (1 minute)", survey, type="primary")
    st.button("Start over", on_click=start_over)


def show_empty(engine: Engine) -> None:
    st.header("No more suggestions", anchor=False)
    st.write("That is every movie we can suggest here. Try something else.")
    st.button("Start over", on_click=start_over)


STAGES = {
    "mood": show_mood,
    "quiz": show_quiz,
    "pick": show_pick,
    "rate": show_rate,
    "enjoy": show_enjoy,
    "empty": show_empty,
}


def main() -> None:
    st.set_page_config(page_title="One Movie", page_icon="🎬")
    engine = get_engine()
    if engine is None:
        st.error("No trained model found. Follow the Setup steps in README.md first.")
        st.stop()
    STAGES.get(st.session_state.get("stage"), show_welcome)(engine)
    st.divider()
    st.caption(
        "Ratings data: MovieLens, from GroupLens at the University of Minnesota. "
        "Not endorsed by them. A non-commercial demo."
    )


main()
