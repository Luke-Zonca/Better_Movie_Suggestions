"""Which movies belong to the same series, and in what order.

MovieLens does not say, so this comes from Wikidata, whose data is free for any use
(CC0). It also lists sequels released after our ratings end in 2023. Those have no
ratings, so the models cannot suggest them, but "you liked the one before" can.

Usage (needs the database, and an internet connection):
    python -m recommender.series --dataset 32m
"""

import argparse
import csv
import io
import os
import re
import sqlite3
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import date

from recommender.datasets import DATASETS, add_dataset_argument, require_file
from recommender.recommend import Answer

USER_AGENT = "movie-series-lookup/0.1"
WIKIDATA_URL = "https://query.wikidata.org/sparql"
RETRY_WAITS = (15, 60, 120, None)  # seconds; None means give up
BATCH_SIZE = 200  # Wikidata stops queries that take over a minute

# Wikidata also groups movies that are not one story, such as everything by a studio.
# Disliking one of those says nothing about the rest, so they are left out.
SERIES_TYPES = {
    "film series", "film trilogy", "animated film series", "film franchise", "media franchise",
    "film duology", "trilogy", "tetralogy", "pentalogy", "hexalogy",
}  # fmt: skip
NOT_ONE_STORY = re.compile(
    r"\bin film\b|\bfeature films?\b|^list of|original movies|\bphase\b|"
    r"\buniverse\b|\bsaga\b|\bcomedies\b",
    re.IGNORECASE,
)
MAX_SERIES_SIZE = 14

# Movies we add ourselves get ids far above any MovieLens id.
FIRST_NEW_ID = 1_000_000_000
# A sequel with fewer Wikipedia-family pages than this is too obscure to suggest.
MIN_PAGES = 15
FIRST_DETAILED_DATE = "2018"  # do not look up details of movies older than this
NOT_FEATURES = {"short film", "animated short film", "television special", "television film"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    series_id INTEGER PRIMARY KEY,
    name      TEXT NOT NULL
);
-- Each movie is in at most one series, so there is one answer to "what is next?".
CREATE TABLE IF NOT EXISTS series_movies (
    movie_id  INTEGER PRIMARY KEY REFERENCES movies(movie_id),
    series_id INTEGER NOT NULL REFERENCES series(series_id),
    position  INTEGER NOT NULL
);
"""


@dataclass(frozen=True)
class SeriesFilm:
    """One movie in a series, as Wikidata describes it."""

    film_id: int  # the number in its Wikidata id
    imdb_id: str
    series_id: int
    released: str  # "2024-02-27", or "" if unknown


# --- Reading Wikidata ---


def secure_context() -> ssl.SSLContext:
    """Python from python.org has no certificates of its own on a Mac, so use the system's."""
    system_certificates = "/etc/ssl/cert.pem"
    return ssl.create_default_context(
        cafile=system_certificates if os.path.exists(system_certificates) else None
    )


def download(request: urllib.request.Request) -> str:
    """Fetch from Wikidata, waiting and trying again when it asks us to slow down."""
    for wait in RETRY_WAITS:
        try:
            with urllib.request.urlopen(
                request, timeout=90, context=secure_context()
            ) as response:
                return response.read().decode()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503) or wait is None:
                raise
            asked = error.headers.get("Retry-After", "")
            time.sleep(max(wait, int(asked) if asked.isdigit() else 0))
    raise AssertionError("unreachable: the last wait is None")


def query_wikidata(query: str) -> list[dict[str, str]]:
    request = urllib.request.Request(
        WIKIDATA_URL,
        data=urllib.parse.urlencode({"query": query}).encode(),
        headers={"Accept": "text/csv", "User-Agent": USER_AGENT},
    )
    return list(csv.DictReader(io.StringIO(download(request))))


def wikidata_number(url: str) -> int:
    return int(url.rsplit("/Q", 1)[1])


def fetch_films() -> list[SeriesFilm]:
    rows = query_wikidata("""
        SELECT ?film ?imdb ?series (MIN(?date) AS ?released) WHERE {
          ?film wdt:P345 ?imdb ; wdt:P179 ?series ; wdt:P31/wdt:P279* wd:Q11424 .
          FILTER(STRSTARTS(?imdb, "tt"))
          FILTER(STRSTARTS(STR(?series), "http://www.wikidata.org/entity/Q"))
          OPTIONAL { ?film wdt:P577 ?date }
        } GROUP BY ?film ?imdb ?series""")
    return [
        SeriesFilm(
            wikidata_number(row["film"]),
            row["imdb"].removeprefix("tt").zfill(7),
            wikidata_number(row["series"]),
            row["released"][:10],
        )
        for row in rows
    ]


def fetch_details(ids: Collection[int]) -> dict[int, tuple[str, set[str], int]]:
    """Return {id: (English name, kinds of thing it is, number of wiki pages)}."""
    details: dict[int, tuple[str, set[str], int]] = {}
    ordered = sorted(ids)
    for start in range(0, len(ordered), BATCH_SIZE):
        values = " ".join(f"wd:Q{id_}" for id_ in ordered[start : start + BATCH_SIZE])
        rows = query_wikidata(f"""
            SELECT ?item ?name ?kind ?pages WHERE {{
              VALUES ?item {{ {values} }}
              ?item wdt:P31/rdfs:label ?kind ; wikibase:sitelinks ?pages .
              FILTER(LANG(?kind) = "en")
              # "mul" is a name that is the same in most languages.
              OPTIONAL {{ ?item rdfs:label ?english FILTER(LANG(?english) = "en") }}
              OPTIONAL {{ ?item rdfs:label ?shared FILTER(LANG(?shared) = "mul") }}
              BIND(COALESCE(?english, ?shared) AS ?name)
              FILTER(BOUND(?name))
            }}""")
        for row in rows:
            id_ = wikidata_number(row["item"])
            entry = details.setdefault(id_, (row["name"], set(), int(row["pages"])))
            entry[1].add(row["kind"])
        time.sleep(1)  # be polite to a free service
    return details


# --- Filling the database ---


def is_real_series(name: str, kinds: Collection[str]) -> bool:
    return not SERIES_TYPES.isdisjoint(kinds) and not NOT_ONE_STORY.search(name)


def store_series(
    conn: sqlite3.Connection,
    films: Iterable[SeriesFilm],
    series_details: Mapping[int, tuple[str, set[str], int]],
    film_details: Mapping[int, tuple[str, set[str], int]],
    min_ratings: int,
    today: str,
) -> None:
    """Replace the series tables, adding recent sequels to the movies table."""
    ours = {
        imdb_id: (movie_id, num_ratings)
        for movie_id, imdb_id, num_ratings in conn.execute(
            "SELECT m.movie_id, m.imdb_id, COALESCE(s.num_ratings, 0) FROM movies m "
            "LEFT JOIN movie_stats s ON s.movie_id = m.movie_id "
            "WHERE m.imdb_id IS NOT NULL AND m.movie_id < ?",
            (FIRST_NEW_ID,),
        )
    }
    newest_rated = conn.execute(
        "SELECT MAX(year) FROM movies m JOIN movie_stats s ON s.movie_id = m.movie_id "
        "WHERE s.num_ratings >= ?",
        (min_ratings,),
    ).fetchone()[0]

    members: dict[int, dict[int, tuple[str, SeriesFilm]]] = defaultdict(dict)
    for film in films:
        if not film.released or film.released > today:
            continue
        movie_id, num_ratings = ours.get(film.imdb_id, (None, 0))
        if num_ratings < min_ratings:
            # Mostly shorts and TV specials. Keep only recent, well-known movies, which
            # have few ratings or none because our data stops in 2023.
            _, kinds, pages = film_details.get(film.film_id, ("", set(), 0))
            is_new = int(film.released[:4]) >= newest_rated
            if not is_new or pages < MIN_PAGES or not kinds or kinds & NOT_FEATURES:
                continue
            if movie_id is None:
                movie_id = FIRST_NEW_ID + film.film_id
        members[film.series_id][movie_id] = (film.released, film)

    # A movie can be in "Star Wars" and "Star Wars original trilogy". Keep the largest.
    taken: set[int] = set()
    with conn:
        for statement in SCHEMA.split(";\n"):
            conn.execute(statement)
        conn.execute("DELETE FROM series_movies")
        conn.execute("DELETE FROM series")
        conn.execute("DELETE FROM movies WHERE movie_id >= ?", (FIRST_NEW_ID,))
        for series_id, found in sorted(members.items(), key=lambda item: -len(item[1])):
            name, kinds, _ = series_details.get(series_id, ("", set(), 0))
            ordered = sorted(
                (released, movie_id)
                for movie_id, (released, _) in found.items()
                if movie_id not in taken
            )
            has_rated = any(movie_id < FIRST_NEW_ID for _, movie_id in ordered)
            if len(found) > MAX_SERIES_SIZE or len(ordered) < 2 or not has_rated:
                continue
            if not is_real_series(name, kinds):
                continue
            conn.execute("INSERT INTO series VALUES (?, ?)", (series_id, name))
            for position, (released, movie_id) in enumerate(ordered):
                if movie_id >= FIRST_NEW_ID:
                    film = found[movie_id][1]
                    conn.execute(
                        "INSERT INTO movies VALUES (?, ?, ?, ?, NULL)",
                        (
                            movie_id,
                            film_details[film.film_id][0],
                            int(released[:4]),
                            film.imdb_id,
                        ),
                    )
                else:  # MovieLens does not know the year of a few new movies
                    conn.execute(
                        "UPDATE movies SET year = ? WHERE movie_id = ? AND year IS NULL",
                        (int(released[:4]), movie_id),
                    )
                conn.execute(
                    "INSERT INTO series_movies VALUES (?, ?, ?)",
                    (movie_id, series_id, position),
                )
                taken.add(movie_id)


# --- Using it ---


class SeriesGuide:
    """Answers questions about series for one user's answers."""

    def __init__(self, conn: sqlite3.Connection | None = None) -> None:
        self.series_of: dict[int, int] = {}
        self.order: dict[int, list[int]] = defaultdict(list)
        if conn is None or not self._has_tables(conn):
            return  # everything still works, just without series
        rows = conn.execute(
            "SELECT movie_id, series_id FROM series_movies ORDER BY series_id, position"
        )
        for movie_id, series_id in rows:
            self.series_of[movie_id] = series_id
            self.order[series_id].append(movie_id)

    @staticmethod
    def _has_tables(conn: sqlite3.Connection) -> bool:
        return bool(
            conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'series_movies'").fetchone()
        )

    def to_avoid(self, profile: Mapping[int, Answer], unseen: Collection[int]) -> set[int]:
        """Return the rest of each disliked series, and sequels to unseen movies."""
        balance: dict[int, int] = defaultdict(int)
        for movie_id, answer in profile.items():
            if movie_id in self.series_of:
                change = {Answer.LIKED: 1, Answer.DISLIKED: -1}.get(answer, 0)
                balance[self.series_of[movie_id]] += change
        avoid = {
            movie_id
            for series_id, total in balance.items()
            if total < 0
            for movie_id in self.order[series_id]
        }
        for movie_id in unseen:
            if movie_id in self.series_of:
                order = self.order[self.series_of[movie_id]]
                avoid.update(order[order.index(movie_id) + 1 :])
        return avoid

    def next_after(self, movie_id: int, seen: Collection[int]) -> int | None:
        """Return the movie after the latest one seen in this movie's series."""
        if movie_id not in self.series_of:
            return None
        order = self.order[self.series_of[movie_id]]
        latest = max((i for i, id_ in enumerate(order) if id_ in seen), default=-1)
        return order[latest + 1] if latest + 1 < len(order) else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Add movie series from Wikidata.")
    add_dataset_argument(parser)
    name = parser.parse_args().dataset
    dataset = DATASETS[name]
    require_file(parser, dataset.db_path, "load_data", name)

    films = fetch_films()
    with closing(sqlite3.connect(dataset.db_path)) as conn:
        known = {row[0] for row in conn.execute("SELECT imdb_id FROM movies")}
        useful = {film.series_id for film in films if film.imdb_id in known}
        recent = {
            film.film_id
            for film in films
            if film.series_id in useful and film.released >= FIRST_DETAILED_DATE
        }
        store_series(
            conn, films, fetch_details(useful), fetch_details(recent),
            dataset.min_ratings, date.today().isoformat(),
        )  # fmt: skip
        counts = [
            conn.execute(sql).fetchone()[0]
            for sql in (
                "SELECT COUNT(*) FROM series",
                "SELECT COUNT(*) FROM series_movies",
                f"SELECT COUNT(*) FROM movies WHERE movie_id >= {FIRST_NEW_ID}",
            )
        ]
    print("{} series with {:,} movies, {} of them newer than our ratings".format(*counts))


if __name__ == "__main__":
    main()
