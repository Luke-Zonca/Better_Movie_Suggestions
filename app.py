"""The web app. All quiz and recommendation logic lives in src/recommender.

Usage:
    streamlit run app.py
"""

import logging
import os
import re
from collections.abc import Callable

import streamlit as st

from recommender import feedback
from recommender.bundle import fetch_if_configured
from recommender.datasets import best_available
from recommender.letterboxd import ExportError, TasteProfile, build_profile, read_export
from recommender.memory import Memory
from recommender.quiz import ANSWERS_NEEDED, Engine, QuizSession, load_engine
from recommender.recommend import MOODS, Answer

NOT_SURE = "Not sure, help me choose"
SURPRISE = "Surprise me"
MAX_UNMATCHED_SHOWN = 50
TITLE_HEIGHT = 125  # pixels
MAX_HISTORY = 50  # steps the "Back" button can go back
YES_NO = ["Yes", "No"]

# Keeps the memory in the visitor's own browser. "text" is what to store: a string
# replaces it, "" erases it, and null leaves it alone. What was already there is
# reported back once, when the page opens.
BROWSER_MEMORY = """
const KEY = "one-movie-memory";
const reported = new WeakSet();
export default function ({ data, parentElement, setStateValue }) {
    try {
        if (!reported.has(parentElement)) {
            reported.add(parentElement);
            setStateValue("found", localStorage.getItem(KEY) || "");
        }
        if (data.text === "") localStorage.removeItem(KEY);
        else if (data.text !== null) localStorage.setItem(KEY, data.text);
    } catch (error) {
        console.warn("This browser does not allow saving.", error);
    }
}
"""
browser_memory = st.components.v2.component("browser_memory", js=BROWSER_MEMORY)


@st.cache_resource(show_spinner="Loading the movie library...")
def get_engine() -> Engine | None:
    """Load the models once and share them between all visitors."""
    fetch_if_configured()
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
#   history   earlier values of the above, for the "Back" button
# These outlast "Start over":
#   memory    the Memory kept in their browser, or None if they have not asked for that
#   loaded    whether their browser has told us what it had kept
#   asked     whether we asked about last time's movie

STEP_KEYS = ("session", "question", "pick", "mood", "taste", "stage")


def step(action: Callable, *args) -> None:
    """Run a button's action, remembering where they were for the "Back" button."""
    before = {key: st.session_state.get(key) for key in STEP_KEYS}
    if before["session"] is not None:
        before["session"] = before["session"].copy()
    history = st.session_state.setdefault("history", [])
    history.append(before)
    del history[:-MAX_HISTORY]
    action(*args)


def go_back() -> None:
    if st.session_state.stage == "enjoy" and st.session_state.get("memory"):
        st.session_state.memory.pending = None  # they are not watching it after all
    st.session_state.update(st.session_state.history.pop())


def saved_answers() -> dict[int, Answer | None]:
    memory = st.session_state.get("memory")
    return memory.answers if memory else {}


def begin(engine: Engine, genre: str | None, taste: TasteProfile | None) -> None:
    """Start the quiz, or ask for a mood first if they did not pick a genre."""
    st.session_state.mood = None
    st.session_state.taste = taste
    if genre is None:
        st.session_state.session = None
        st.session_state.stage = "mood"
    else:
        st.session_state.session = engine.start(genre, taste, saved_answers())
        advance_quiz()


def choose_mood(engine: Engine, mood: str) -> None:
    """Start with a mood, or switch to it while keeping the answers so far."""
    genre = None if mood == SURPRISE else mood
    st.session_state.mood = mood
    if st.session_state.session is None:
        st.session_state.session = engine.start(
            genre, st.session_state.taste, saved_answers()
        )
    else:
        st.session_state.session.change_genre(genre)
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


def turn_down_pick() -> None:
    st.session_state.session.set_aside(st.session_state.pick.movie_id)
    show_next_pick()


def accept_pick() -> None:
    movie_id = st.session_state.pick.movie_id
    st.session_state.session.set_aside(movie_id)
    if st.session_state.get("memory"):
        st.session_state.memory.pending = movie_id
    st.session_state.stage = "enjoy"


def go_to(stage: str) -> None:
    st.session_state.stage = stage


def start_over() -> None:
    for key in (*STEP_KEYS, "history"):
        st.session_state.pop(key, None)


def forget_me() -> None:
    st.session_state.memory = None
    st.session_state.erase = True


def set_remembering() -> None:
    if st.session_state.remember:
        st.session_state.memory = Memory(pending=st.session_state.pick.movie_id)
    else:
        forget_me()


def answer_follow_up(answer: Answer | None, watched: str) -> None:
    """Record how last time's movie went. The answer is None if they did not see it."""
    memory: Memory = st.session_state.memory
    movie_id = memory.pending
    if answer is not None:
        memory.answers[movie_id] = answer
    if watched != "not yet":
        memory.pending = None
    st.session_state.asked = True
    liked = answer.name.lower() if answer is not None else None
    send_feedback(movie_id, {"watched last pick": watched, "liked last pick": liked})


def send_feedback(movie_id: int, answers: dict[str, object]) -> bool:
    """Save answers if a questionnaire is set up. A failure must not stop the app."""
    if not feedback.is_configured():
        return False
    try:
        feedback.save_feedback(movie_id, answers)
    except Exception:
        logging.exception("Could not save feedback")
        return False
    return True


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


def show_back() -> None:
    if st.session_state.get("history"):
        st.button("← Back", type="tertiary", on_click=go_back)


def show_follow_up(engine: Engine) -> None:
    """Ask about the movie they said they would watch last time."""
    memory: Memory | None = st.session_state.get("memory")
    if not memory or memory.pending is None or st.session_state.get("asked"):
        return
    with st.container(border=True):
        st.write(f"Last time you chose **{title_of(engine, memory.pending)}**. How was it?")
        show_answer_buttons(answer_follow_up, "yes")
        if feedback.is_configured():
            st.caption("We also save this answer, without anything that says who you are.")
        later, never = st.columns(2)
        for column, label, watched in (
            (later, "Haven't watched it yet", "not yet"),
            (never, "Changed my mind", "no"),
        ):
            column.button(
                label, width="stretch", on_click=answer_follow_up, args=(None, watched)
            )


def show_welcome(engine: Engine) -> None:
    st.title("One movie. Picked for you.", anchor=False)
    show_follow_up(engine)
    st.write(
        f"Rate {ANSWERS_NEEDED} movies you have seen and get one recommendation, based on "
        "what people with similar taste also liked."
    )
    if num_rated := sum(answer is not None for answer in saved_answers().values()):
        note, forget = st.columns([3, 1], vertical_alignment="center")
        movies = "movie" if num_rated == 1 else "movies"
        note.caption(f"Welcome back. We remember {num_rated} {movies} you rated.")
        forget.button("Forget me", type="tertiary", on_click=forget_me)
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
        on_click=step,
        args=(begin, engine, None if genre == NOT_SURE else genre, taste),
    )


def show_mood(engine: Engine) -> None:
    st.header("What sounds good tonight?", anchor=False)
    for mood in [*MOODS, SURPRISE]:
        if mood != st.session_state.mood:  # when switching, leave out the current one
            st.button(mood, width="stretch", on_click=step, args=(choose_mood, engine, mood))
    show_back()


def show_answer_buttons(on_click: Callable, *args) -> None:
    """Show the three answers. A click calls on_click(answer, *args)."""
    choices = {
        "👍 Liked it": Answer.LIKED,
        "😐 It was OK": Answer.OK,
        "👎 Didn't like it": Answer.DISLIKED,
    }
    for column, (label, answer) in zip(st.columns(len(choices)), choices.items()):
        column.button(label, width="stretch", on_click=on_click, args=(answer, *args))


def show_quiz(engine: Engine) -> None:
    session: QuizSession = st.session_state.session
    answered = min(len(session.profile), ANSWERS_NEEDED)
    st.progress(answered / ANSWERS_NEEDED, text=f"{answered} of {ANSWERS_NEEDED} movies rated")
    st.caption("Have you seen this one?")
    # A fixed height keeps the buttons still when a long title takes two lines.
    with st.container(height=TITLE_HEIGHT, border=False):
        st.header(title_of(engine, st.session_state.question), anchor=False)

    show_answer_buttons(lambda answer: step(answer_question, answer))
    st.button("Haven't seen it", width="stretch", on_click=step, args=(answer_question, None))
    if answered == ANSWERS_NEEDED:
        st.caption("We need at least one movie you liked, so here is another.")
    show_back()


def show_movie(engine: Engine) -> None:
    pick = st.session_state.pick
    with st.container(border=True):
        mood = st.session_state.mood
        if pick.branched_out:
            st.caption("Something different, outside what you picked")
        else:
            st.caption(f"{mood} for tonight" if mood in MOODS else "Tonight, watch")
        st.title(title_of(engine, pick.movie_id), anchor=False)
        if pick.because_of:
            reasons = " and ".join(f"**{title_of(engine, id_)}**" for id_ in pick.because_of)
            start = "Next in the series, because" if pick.next_in_series else "Because"
            st.write(f"{start} you liked {reasons}.")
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
        "No, I'll watch it", type="primary", width="stretch", on_click=step, args=(accept_pick,)
    )
    seen.button("Yes, I've seen it", width="stretch", on_click=step, args=(go_to, "rate"))
    st.button(
        "No, and I don't want to", width="stretch", on_click=step, args=(turn_down_pick,)
    )
    if st.session_state.mood:
        st.button(
            "Try a different mood", type="tertiary", on_click=step, args=(go_to, "mood")
        )
    show_back()


def show_rate(engine: Engine) -> None:
    show_movie(engine)
    st.write("Did you like it? Your answer improves the next pick.")
    show_answer_buttons(lambda answer: step(rate_pick, answer))
    show_back()


def show_questionnaire() -> None:
    movie_id = st.session_state.pick.movie_id
    if st.session_state.get("sent_for") == movie_id:
        st.write("Thank you, that helps.")
        return
    with st.form("questionnaire"):
        st.write("**Four quick questions?** Anonymous, and you can skip any of them.")
        answers = {
            "heard of it": st.radio(
                "Had you heard of this movie before?", YES_NO, index=None, horizontal=True
            ),
            "likely to watch": st.radio(
                "How likely are you to watch it this week? (1 = no, 5 = surely)",
                range(1, 6),
                index=None,
                horizontal=True,
            ),
            "reason made sense": st.radio(
                "Did the reason we gave make sense?", YES_NO, index=None, horizontal=True
            ),
            "confusing": st.text_input(
                "Was anything confusing or annoying?", max_chars=feedback.MAX_ANSWER_LENGTH
            ),
        }
        sent = st.form_submit_button("Send")
    if not sent:
        return
    if send_feedback(movie_id, answers):
        st.session_state.sent_for = movie_id
        st.rerun()
    st.warning("Sorry, that could not be sent. Please try again.")


def show_enjoy(engine: Engine) -> None:
    show_movie(engine)
    st.success("Enjoy the movie!")
    st.toggle(
        "Remember my ratings on this device",
        value=st.session_state.get("memory") is not None,
        key="remember",
        on_change=set_remembering,
        help="Next time you can skip the questions, and we ask how this movie was. It is "
        "kept in your browser, not by us. Uploaded Letterboxd files are never kept.",
    )
    if feedback.is_configured():
        show_questionnaire()
    survey = os.environ.get("FEEDBACK_URL")  # set only while a pilot is running
    if survey:
        st.link_button("Tell us what you think (1 minute)", survey, type="primary")
    st.button("Start over", on_click=start_over)
    show_back()


def show_empty(engine: Engine) -> None:
    st.header("No more suggestions", anchor=False)
    st.write("That is every movie we can suggest here. Try something else.")
    st.button("Start over", on_click=start_over)
    show_back()


STAGES = {
    "mood": show_mood,
    "quiz": show_quiz,
    "pick": show_pick,
    "rate": show_rate,
    "enjoy": show_enjoy,
    "empty": show_empty,
}


def sync_memory(engine: Engine) -> None:
    """Load what the browser kept when the page opens, and keep it up to date."""
    memory: Memory | None = st.session_state.get("memory")
    if memory and st.session_state.get("session"):
        memory.answers = dict(st.session_state.session.entered)
    text = memory.to_text() if memory else None
    if st.session_state.pop("erase", False):
        text = ""
    found = browser_memory(
        key="browser_memory", data={"text": text}, on_found_change=lambda: None
    ).found
    if found is not None and not st.session_state.get("loaded"):
        st.session_state.loaded = True
        if memory is None and (loaded := Memory.from_text(found, engine.titles)):
            st.session_state.memory = loaded
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="One Movie", page_icon="🎬")
    engine = get_engine()
    if engine is None:
        st.error("No trained model found. Follow the Setup steps in README.md first.")
        st.stop()
    STAGES.get(st.session_state.get("stage"), show_welcome)(engine)
    sync_memory(engine)
    st.divider()
    st.caption(
        "Ratings data: MovieLens, from GroupLens at the University of Minnesota. "
        "Not endorsed by them. A non-commercial demo."
    )


main()
