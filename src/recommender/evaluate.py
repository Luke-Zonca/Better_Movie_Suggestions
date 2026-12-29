"""Compare the models by simulating the quiz on users they have never seen.

For each test user we reveal a few of their ratings, chosen the way the quiz
chooses questions, and check whether the other movies they liked get recommended.
With --upload we reveal half of their ratings instead, like a Letterboxd export.

Usage:
    python -m recommender.evaluate
    python -m recommender.evaluate --upload
    python -m recommender.evaluate --dataset 32m
"""

import argparse
import sqlite3
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from recommender.als import train_als
from recommender.datasets import DATASETS, SMALL, add_dataset_argument, require_file
from recommender.letterboxd import liked_movies
from recommender.load_data import refresh_stats
from recommender.quiz import ANSWERS_NEEDED, QuestionPicker
from recommender.recommend import AlsRecommender, Recommender
from recommender.similarity import train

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


def split_users(
    conn: sqlite3.Connection, num_test: int = SMALL.num_test_users
) -> tuple[list[int], list[int]]:
    """Return (training users, test users)."""
    rows = conn.execute("SELECT DISTINCT user_id FROM ratings ORDER BY user_id")
    users = np.array([user_id for (user_id,) in rows])
    np.random.default_rng(SPLIT_SEED).shuffle(users)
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
        refresh_stats(copy)
    return copy


def load_user(conn: sqlite3.Connection, user_id: int) -> dict[int, float]:
    """Return one user's ratings as {movie id: stars}."""
    return dict(
        conn.execute(
            "SELECT movie_id, rating FROM ratings WHERE user_id = ? ORDER BY movie_id",
            (user_id,),
        )
    )


def load_genre(conn: sqlite3.Connection, genre: str | None) -> set[int] | None:
    """Return the ids of all movies in a genre, or None for "anything"."""
    if genre is None:
        return None
    rows = conn.execute(
        "SELECT mg.movie_id FROM movie_genres mg "
        "JOIN genres g ON g.genre_id = mg.genre_id WHERE g.name = ?",
        (genre,),
    )
    return {movie_id for (movie_id,) in rows}


def make_upload_cases(
    conn: sqlite3.Connection,
    user_ids: list[int],
    genre: str | None = None,
    trials: int = TRIALS_PER_USER,
) -> list[Case]:
    """Simulate uploads: reveal a random half of each user's ratings.

    The upload covers every genre, but only likes in the chosen genre are targets.
    """
    rng = np.random.default_rng(SPLIT_SEED)
    in_genre = load_genre(conn, genre)

    cases = []
    for user_id in user_ids:
        ratings = load_user(conn, user_id)
        liked = liked_movies(ratings)
        for _ in range(trials):
            shuffled = rng.permutation(list(ratings)).tolist()
            half = len(shuffled) // 2
            uploaded, hidden = shuffled[:half], shuffled[half:]
            # Judged on the uploaded half alone, just as a real export would be.
            answers = liked_movies({id_: ratings[id_] for id_ in uploaded})
            targets = frozenset(
                id_
                for id_ in hidden
                if liked[id_] and (in_genre is None or id_ in in_genre)
            )
            if targets:
                cases.append(Case(user_id, tuple(answers.items()), targets))
    return cases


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
    in_genre = load_genre(conn, genre)

    cases = []
    for user_id in user_ids:
        liked = liked_movies(load_user(conn, user_id))
        if in_genre is not None:
            liked = {id_: value for id_, value in liked.items() if id_ in in_genre}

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
    ranker: Ranker, cases: list[Case], num_answers: int | None = ANSWERS_NEEDED
) -> tuple[pd.DataFrame, set[int]]:
    """Return (each user's average metrics, every movie recommended to anyone).

    `num_answers=None` reveals all of each case's answers.
    """
    rows = []
    recommended: set[int] = set()
    for case in cases:
        profile = dict(case.answers[:num_answers])
        # Skip all the possible questions even when fewer are revealed, so every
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


def most_common_pick(ranker: Ranker, cases: list[Case], num_answers: int | None) -> float:
    """Return the share of quizzes that end in the single most common first pick."""
    picks = Counter(
        ranker(dict(case.answers[:num_answers]), {id_ for id_, _ in case.answers})[0]
        for case in cases
    )
    return picks.most_common(1)[0][1] / len(cases)


def make_baseline(recommender: Recommender, genre: str | None = None) -> Ranker:
    """Rank by popularity, which is what an empty profile gives."""

    def rank(profile: dict[int, bool], skip: set[int]) -> list[int]:
        picks = recommender.recommend({}, genre, TOP_N, exclude=skip | set(profile))
        return [pick.movie_id for pick in picks]

    return rank


def make_ranker(recommender: Recommender, genre: str | None = None) -> Ranker:
    """Rank by the recommender's own scores."""

    def rank(profile: dict[int, bool], skip: set[int]) -> list[int]:
        picks = recommender.recommend(profile, genre, TOP_N, exclude=skip)
        return [pick.movie_id for pick in picks]

    return rank


def margin_of_error(per_user: pd.Series) -> float:
    """Return the half-width of a 95% confidence interval for the average."""
    return 1.96 * per_user.std() / np.sqrt(len(per_user))


def plot_hit_rates(hit_rates: dict[str, list[float]], path: Path) -> None:
    """Plot Hit@10 against the number of quiz answers, one line per model."""
    import matplotlib

    matplotlib.use("Agg")  # draw to a file; no window needed
    import matplotlib.pyplot as plt

    colors = {"Item-item": "#257de0", "Popularity baseline": "#f47230", "ALS": "#00b894"}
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
    # Zoom in to the nearest 10%, because the gaps between the lines are the point.
    every_rate = np.array(list(hit_rates.values()))
    ax.set_ylim(np.floor(every_rate.min() * 10) / 10, np.ceil(every_rate.max() * 10) / 10)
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
    add_dataset_argument(parser)
    parser.add_argument("--genre", help="evaluate within one genre; omit for anything")
    parser.add_argument(
        "--upload", action="store_true", help="simulate a Letterboxd upload instead of the quiz"
    )
    parser.add_argument("--plot", type=Path, help=f"save the chart, e.g. {DEFAULT_PLOT_PATH}")
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    require_file(parser, dataset.db_path, "load_data", args.dataset)
    if args.upload and args.plot:
        parser.error("--plot shows quiz answers, so it does not work with --upload")

    with closing(sqlite3.connect(dataset.db_path)) as conn:
        _, test_users = split_users(conn, dataset.num_test_users)
        with closing(copy_without_users(conn, test_users)) as train_conn:
            model = train(train_conn, dataset.min_ratings, dataset.shrinkage)
            als = train_als(train_conn, dataset.min_ratings, dataset.als_regularization)
            options = {"min_ratings": dataset.min_ratings, "prior_weight": dataset.prior_weight}
            recommender = Recommender(train_conn, model, **options)
            als_recommender = AlsRecommender(train_conn, model, als, **options)
            picker = QuestionPicker(train_conn, recommender)
        if args.genre is not None and args.genre not in recommender.genres:
            parser.error(f"unknown genre; choose from: {', '.join(recommender.genres)}")
        if args.upload:
            cases = make_upload_cases(conn, test_users, args.genre)
        else:
            cases = make_cases(conn, test_users, picker, args.genre)
    if not cases:
        parser.error("no test user has rated enough movies in this genre")

    rankers = {
        "Popularity baseline": make_baseline(recommender, args.genre),
        "Item-item": make_ranker(recommender, args.genre),
        "ALS": make_ranker(als_recommender, args.genre),
    }
    num_answers = None if args.upload else ANSWERS_NEEDED
    results = {name: evaluate(ranker, cases, num_answers) for name, ranker in rankers.items()}

    num_users = len({case.user_id for case in cases})
    revealed = "half of all ratings" if args.upload else f"{ANSWERS_NEEDED} answers"
    print(f"{num_users} test users, {len(cases)} simulations, {revealed} revealed\n")
    print("| Model | Hit@1 | Hit@10 | NDCG@10 | Coverage | Same first pick |")
    print("|---|---|---|---|---|---|")
    for name, (per_user, recommended) in results.items():
        averages = " | ".join(f"{per_user[metric].mean():.3f}" for metric in METRICS)
        coverage = len(recommended) / recommender.in_genre(args.genre).sum()
        same = most_common_pick(rankers[name], cases, num_answers)
        print(f"| {name} | {averages} | {coverage:.1%} | {same:.1%} |")

    for better, worse in [("Item-item", "Popularity baseline"), ("ALS", "Item-item")]:
        print(f"\n{better} minus {worse} (95% confidence):")
        difference = results[better][0] - results[worse][0]
        for metric in METRICS:
            error = margin_of_error(difference[metric])
            print(f"  {metric:<8}{difference[metric].mean():+.3f} ± {error:.3f}")

    if args.upload:
        return  # an upload has no "number of answers" to vary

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
