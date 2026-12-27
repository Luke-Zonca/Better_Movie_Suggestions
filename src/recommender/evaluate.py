"""Compare the models by simulating the quiz on users they have never seen.

For each test user we reveal a few of their ratings, chosen the way the quiz
chooses questions, and check whether the other movies they liked get recommended.

Usage:
    python -m recommender.evaluate
"""

import argparse
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from recommender.load_data import DEFAULT_DB_PATH
from recommender.quiz import ANSWERS_NEEDED, QuestionPicker
from recommender.recommend import Recommender
from recommender.similarity import train

TEST_SHARE = 0.2
SPLIT_SEED = 0
# The quiz has some randomness, so each user takes it several times.
TRIALS_PER_USER = 5
MAX_ANSWERS = 5
TOP_N = 10
METRICS = ["Hit@1", "Hit@10", "NDCG@10"]

DEFAULT_PLOT_PATH = Path("docs/hit_rate_by_answers.png")

# A model takes the answers so far and the movies to skip, and returns a ranking.
Ranker = Callable[[dict[int, bool], set[int]], list[int]]


@dataclass(frozen=True)
class Case:
    """One simulated quiz: the answers given, and the likes left to find."""

    user_id: int
    answers: tuple[tuple[int, bool], ...]  # (movie id, liked?) in the order asked
    targets: frozenset[int]


def split_users(conn: sqlite3.Connection) -> tuple[list[int], list[int]]:
    """Return (training users, test users)."""
    rows = conn.execute("SELECT DISTINCT user_id FROM ratings ORDER BY user_id")
    users = np.array([user_id for (user_id,) in rows])
    np.random.default_rng(SPLIT_SEED).shuffle(users)
    num_test = round(len(users) * TEST_SHARE)
    return users[num_test:].tolist(), users[:num_test].tolist()


def copy_without_users(conn: sqlite3.Connection, user_ids: list[int]) -> sqlite3.Connection:
    """Return an in-memory copy of the database with these users' ratings removed.

    Models are built from the copy, so nothing about a test user can leak in: not
    through similarities, popularity, or the choice of quiz questions.
    """
    copy = sqlite3.connect(":memory:")
    conn.backup(copy)
    with copy:
        copy.executemany("DELETE FROM ratings WHERE user_id = ?", [(id_,) for id_ in user_ids])
    return copy


def make_cases(
    conn: sqlite3.Connection,
    user_ids: list[int],
    picker: QuestionPicker,
    genre: str | None = None,
    trials: int = TRIALS_PER_USER,
) -> list[Case]:
    """Simulate quizzes for these users.

    Users only get asked about movies they rated: we cannot know whether they have
    seen the others. "Liked" means at or above the user's own average rating.
    """
    rng = np.random.default_rng(SPLIT_SEED)
    movies_in_genre = None
    if genre is not None:
        movies_in_genre = {
            movie_id
            for (movie_id,) in conn.execute(
                "SELECT mg.movie_id FROM movie_genres mg "
                "JOIN genres g ON g.genre_id = mg.genre_id WHERE g.name = ?",
                (genre,),
            )
        }

    cases = []
    for user_id in user_ids:
        ratings = dict(
            conn.execute("SELECT movie_id, rating FROM ratings WHERE user_id = ?", (user_id,))
        )
        average = sum(ratings.values()) / len(ratings)
        liked = {id_: rating >= average for id_, rating in ratings.items()}
        if movies_in_genre is not None:
            liked = {id_: value for id_, value in liked.items() if id_ in movies_in_genre}

        for _ in range(trials):
            asked: list[int] = []
            while len(asked) < MAX_ANSWERS:
                movie_id = picker.pick(rng, genre, asked=asked, only=liked)
                if movie_id is None:
                    break
                asked.append(movie_id)
            targets = frozenset(id_ for id_ in liked if liked[id_] and id_ not in asked)
            if len(asked) == MAX_ANSWERS and targets:
                answers = tuple((id_, liked[id_]) for id_ in asked)
                cases.append(Case(user_id, answers, targets))
    return cases


def ndcg(ranking: list[int], targets: frozenset[int]) -> float:
    """Score hits by position: finding a liked movie at rank 1 beats rank 10."""
    gain = sum(1 / np.log2(i + 2) for i, id_ in enumerate(ranking) if id_ in targets)
    best_possible = sum(1 / np.log2(i + 2) for i in range(min(len(targets), TOP_N)))
    return gain / best_possible


def evaluate(
    ranker: Ranker, cases: list[Case], num_answers: int = ANSWERS_NEEDED
) -> tuple[pd.DataFrame, set[int]]:
    """Return (each user's average metrics, every movie recommended to anyone)."""
    rows = []
    recommended: set[int] = set()
    for case in cases:
        profile = dict(case.answers[:num_answers])
        # Skip all five possible questions even when fewer are revealed, so every
        # number of answers is judged on exactly the same task.
        ranking = ranker(profile, {id_ for id_, _ in case.answers})[:TOP_N]
        recommended.update(ranking)
        hits = [id_ in case.targets for id_ in ranking]
        rows.append((case.user_id, any(hits[:1]), any(hits), ndcg(ranking, case.targets)))
    results = pd.DataFrame(rows, columns=["user_id", *METRICS]).astype(
        {"Hit@1": float, "Hit@10": float}
    )
    # Average within each user first, so that every user counts equally.
    return results.groupby("user_id").mean(), recommended


def make_rankers(recommender: Recommender, genre: str | None = None) -> dict[str, Ranker]:
    """Return the models to compare. An empty profile gives the baseline."""

    def baseline(profile: dict[int, bool], skip: set[int]) -> list[int]:
        picks = recommender.recommend({}, genre, TOP_N, exclude=skip | set(profile))
        return [pick.movie_id for pick in picks]

    def item_item(profile: dict[int, bool], skip: set[int]) -> list[int]:
        picks = recommender.recommend(profile, genre, TOP_N, exclude=skip)
        return [pick.movie_id for pick in picks]

    return {"Popularity baseline": baseline, "Item-item": item_item}


def margin_of_error(per_user: pd.Series) -> float:
    """Return the half-width of a 95% confidence interval for the average."""
    return 1.96 * per_user.std() / np.sqrt(len(per_user))


def plot_hit_rates(hit_rates: dict[str, list[float]], path: Path) -> None:
    """Plot Hit@10 against the number of quiz answers, one line per model."""
    import matplotlib

    matplotlib.use("Agg")  # draw to a file; no window needed
    import matplotlib.pyplot as plt

    colors = {"Item-item": "#257de0", "Popularity baseline": "#f47230"}
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    counts = range(1, MAX_ANSWERS + 1)
    for name, rates in hit_rates.items():
        ax.plot(
            counts, rates, color=colors[name], linewidth=2, marker="o", markersize=6, label=name
        )
        ax.annotate(
            f"{rates[-1]:.0%}", (MAX_ANSWERS, rates[-1]), xytext=(9, 0),
            textcoords="offset points", va="center", color="#191919",
        )
    ax.set_title("How many quiz answers are worth asking for?", loc="left", color="#191919")
    ax.set_xlabel("Answers given", color="#666666")
    ax.set_ylabel("Hit@10", color="#666666")
    ax.set_xticks(counts)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.legend(frameon=False, loc="lower right", labelcolor="#191919")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the models on held-out users.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--genre", help="evaluate within one genre; omit for anything")
    parser.add_argument("--plot", type=Path, help=f"save the chart, e.g. {DEFAULT_PLOT_PATH}")
    args = parser.parse_args()
    if not args.db.exists():
        parser.error(f"{args.db} not found; run: python -m recommender.load_data")

    with closing(sqlite3.connect(args.db)) as conn:
        _, test_users = split_users(conn)
        with closing(copy_without_users(conn, test_users)) as train_conn:
            model = train(train_conn)
            recommender = Recommender(train_conn, model)
            picker = QuestionPicker(train_conn, recommender)
        if args.genre is not None and args.genre not in recommender.genres:
            parser.error(f"unknown genre; choose from: {', '.join(recommender.genres)}")
        cases = make_cases(conn, test_users, picker, args.genre)
    if not cases:
        parser.error("no test user has rated enough movies in this genre")

    rankers = make_rankers(recommender, args.genre)
    results = {name: evaluate(ranker, cases) for name, ranker in rankers.items()}

    num_users = len({case.user_id for case in cases})
    print(f"{num_users} test users, {len(cases)} simulated quizzes, {ANSWERS_NEEDED} answers each\n")
    print("| Model | Hit@1 | Hit@10 | NDCG@10 | Coverage |")
    print("|---|---|---|---|---|")
    for name, (per_user, recommended) in results.items():
        averages = " | ".join(f"{per_user[metric].mean():.3f}" for metric in METRICS)
        coverage = len(recommended) / recommender.in_genre(args.genre).sum()
        print(f"| {name} | {averages} | {coverage:.1%} |")

    print("\nItem-item minus baseline (95% confidence):")
    difference = results["Item-item"][0] - results["Popularity baseline"][0]
    for metric in METRICS:
        error = margin_of_error(difference[metric])
        print(f"  {metric:<8}{difference[metric].mean():+.3f} ± {error:.3f}")

    hit_rates = {
        name: [
            evaluate(ranker, cases, count)[0]["Hit@10"].mean()
            for count in range(1, MAX_ANSWERS + 1)
        ]
        for name, ranker in rankers.items()
    }
    print("\nHit@10 by number of answers:")
    for name, rates in hit_rates.items():
        print(f"  {name:<21}" + "  ".join(f"{rate:.3f}" for rate in rates))
    if args.plot:
        plot_hit_rates(hit_rates, args.plot)
        print(f"\nSaved {args.plot}")


if __name__ == "__main__":
    main()
