"""Who directed each movie and who is in it, from Wikidata (free for any use).

Usage (needs the database, and an internet connection; takes up to an hour):
    python -m recommender.credits --dataset 32m
"""

import argparse
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass

from recommender.datasets import DATASETS, add_dataset_argument, require_file
from recommender.series import (
    BATCH_SIZE,
    USER_AGENT,
    download,
    fetch_details,
    query_wikidata,
    wikidata_number,
)

ENTITIES_URL = "https://www.wikidata.org/w/api.php"
ENTITIES_PER_REQUEST = 50  # the most it allows
DIRECTOR, CAST_MEMBER, VOICE_ACTOR = "P57", "P161", "P725"
MAX_DIRECTORS, MAX_CAST = 2, 3

# Names are only ever shown, never searched, so one text column each is enough.
SCHEMA = """
CREATE TABLE IF NOT EXISTS credits (
    movie_id  INTEGER PRIMARY KEY REFERENCES movies(movie_id),
    directors TEXT NOT NULL,   -- "Joel Coen, Ethan Coen"
    actors    TEXT NOT NULL
)
"""


@dataclass(frozen=True)
class Credits:
    directors: str = ""
    actors: str = ""


def batches(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def find_films(imdb_ids: Sequence[str]) -> dict[int, str]:
    """Return {Wikidata number: IMDb id}."""
    found = {}
    for batch in batches(imdb_ids, BATCH_SIZE):
        values = " ".join(f'"tt{id_}"' for id_ in batch)
        rows = query_wikidata(
            f"SELECT ?film ?imdb WHERE {{ VALUES ?imdb {{ {values} }} ?film wdt:P345 ?imdb }}"
        )
        found |= {wikidata_number(row["film"]): row["imdb"].removeprefix("tt") for row in rows}
        time.sleep(0.5)  # be polite to a free service
    return found


def people_in(claims: Mapping, role: str, limit: int) -> list[int]:
    """Return the first few people listed, who are usually the leads."""
    ids = [
        statement["mainsnak"]["datavalue"]["value"]["numeric-id"]
        for statement in claims.get(role, [])
        if statement["rank"] != "deprecated" and "datavalue" in statement["mainsnak"]
    ]
    return list(dict.fromkeys(ids))[:limit]


def fetch_people(films: Sequence[int]) -> dict[int, tuple[list[int], list[int]]]:
    """Return {film: (directors, cast)}, all as Wikidata numbers.

    This uses a different service from the queries above, because only this one keeps
    the order of the cast list.
    """
    people = {}
    for batch in batches(films, ENTITIES_PER_REQUEST):
        parameters = {
            "action": "wbgetentities",
            "ids": "|".join(f"Q{film}" for film in batch),
            "props": "claims",
            "format": "json",
        }
        request = urllib.request.Request(
            f"{ENTITIES_URL}?{urllib.parse.urlencode(parameters)}",
            headers={"User-Agent": USER_AGENT},
        )
        entities = json.loads(download(request))["entities"]
        for id_, entity in entities.items():
            claims = entity.get("claims", {})
            people[int(id_.removeprefix("Q"))] = (
                people_in(claims, DIRECTOR, MAX_DIRECTORS),
                # Animated movies usually list voice actors instead.
                people_in(claims, CAST_MEMBER, MAX_CAST)
                or people_in(claims, VOICE_ACTOR, MAX_CAST),
            )
        time.sleep(1)
    return people


def store_credits(conn: sqlite3.Connection, credits: Mapping[int, Credits]) -> None:
    with conn:
        conn.execute(SCHEMA)
        conn.execute("DELETE FROM credits")
        conn.executemany(
            "INSERT INTO credits VALUES (?, ?, ?)",
            [(id_, credit.directors, credit.actors) for id_, credit in credits.items()],
        )


def load_credits(conn: sqlite3.Connection) -> dict[int, Credits]:
    """Return {movie id: Credits}, or nothing if they were never fetched."""
    exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'credits'").fetchone()
    if not exists:
        return {}
    rows = conn.execute("SELECT movie_id, directors, actors FROM credits")
    return {movie_id: Credits(directors, actors) for movie_id, directors, actors in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Add directors and actors from Wikidata.")
    add_dataset_argument(parser)
    name = parser.parse_args().dataset
    dataset = DATASETS[name]
    require_file(parser, dataset.db_path, "load_data", name)

    with closing(sqlite3.connect(dataset.db_path)) as conn:
        # Movies the app can show: rated often enough, or added as a new sequel.
        rows = conn.execute(
            "SELECT m.imdb_id, m.movie_id FROM movies m "
            "LEFT JOIN movie_stats s ON s.movie_id = m.movie_id "
            "WHERE m.imdb_id IS NOT NULL AND (s.num_ratings >= ? OR s.movie_id IS NULL)",
            (dataset.min_ratings,),
        )
        movie_ids = dict(rows.fetchall())
        films = find_films(sorted(movie_ids))
        people = fetch_people(sorted(films))
        everyone = {id_ for roles in people.values() for role in roles for id_ in role}
        names = {id_: details[0] for id_, details in fetch_details(everyone).items()}

        def join(ids: list[int]) -> str:
            return ", ".join(names[id_] for id_ in ids if id_ in names)

        credits = {
            movie_ids[films[film]]: Credits(join(directors), join(cast))
            for film, (directors, cast) in people.items()
        }
        store_credits(conn, credits)
    with_cast = sum(bool(credit.actors) for credit in credits.values())
    print(f"Credits for {len(credits):,} of {len(movie_ids):,} movies, {with_cast:,} with a cast")


if __name__ == "__main__":
    main()
