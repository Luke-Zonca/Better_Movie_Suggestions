"""Posters, plots and where to stream a movie, from the Streaming Availability API.

STREAMING_API_KEY turns this on. The free plan allows 1,000 lookups a month, so each
answer is kept: in memory, and in the online database if there is one. Any failure just
means less to show. The API's terms allow this use, but not training a model on it.
https://developers.movieofthenight.com/terms-and-conditions
"""

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from textwrap import shorten

from recommender import database
from recommender.series import secure_context

KEY_SETTING = "STREAMING_API_KEY"
COUNTRY_SETTING = "STREAMING_COUNTRY"  # two letters; "us" if not set
API_URL = "https://api.movieofthenight.com/v4/shows/tt{imdb_id}?country={country}"
MAX_PLOT = 300  # characters
TIMEOUT = 4  # seconds; someone is waiting
STREAMING_DAYS = 7  # services change what they offer all the time
POSTER_DAYS = 300  # poster addresses work for a year
PAUSE_AFTER_FAILURE = 600  # seconds before trying a failing API again

SCHEMA = """
CREATE TABLE IF NOT EXISTS movie_details (
    imdb_id    TEXT NOT NULL,
    country    TEXT NOT NULL,
    fetched_on TEXT NOT NULL,
    details    TEXT NOT NULL,   -- JSON
    PRIMARY KEY (imdb_id, country)
)
"""


@dataclass(frozen=True)
class Service:
    name: str
    link: str


@dataclass(frozen=True)
class Details:
    fetched_on: str
    poster: str = ""
    plot: str = ""
    included: tuple[Service, ...] = ()  # free, or part of a subscription
    paid: tuple[Service, ...] = ()  # rent or buy

    def age(self, today: date) -> int:
        return (today - date.fromisoformat(self.fetched_on)).days

    def to_text(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_text(cls, text: str) -> "Details":
        data = json.loads(text)
        for kind in ("included", "paid"):
            data[kind] = tuple(Service(**service) for service in data[kind])
        return cls(**data)


def only_https(url: object) -> str:
    """Links come from outside, so refuse anything but a normal web address."""
    return url if isinstance(url, str) and url.startswith("https://") else ""


def parse_show(show: dict, country: str, today: date) -> Details:
    services: dict[str, dict[str, Service]] = {"included": {}, "paid": {}}
    for option in show.get("streamingOptions", {}).get(country, []):
        kind = "included" if option["type"] in ("free", "subscription") else "paid"
        # An add-on is a channel bought inside another service, such as Prime Video.
        name = option["service"]["name"]
        if option["type"] == "addon":
            name = f"{option['addon']['name']} on {name}"
        link = only_https(option.get("link"))
        if link:
            services[kind].setdefault(name, Service(name, link))
    paid = [
        service for name, service in services["paid"].items() if name not in services["included"]
    ]
    return Details(
        fetched_on=today.isoformat(),
        poster=only_https(show.get("imageSet", {}).get("verticalPoster", {}).get("w360")),
        plot=shorten(show.get("overview") or "", MAX_PLOT, placeholder="..."),
        included=tuple(services["included"].values()),
        paid=tuple(paid),
    )


class DetailsFinder:
    """Looks movies up, shared by all visitors."""

    def __init__(self) -> None:
        self.key = os.environ.get(KEY_SETTING)
        country = os.environ.get(COUNTRY_SETTING, "us").strip().lower()
        self.country = country if re.fullmatch("[a-z]{2}", country) else "us"
        self._kept: dict[str, Details] = {}
        self._paused_until = 0.0

    def find(self, imdb_id: str | None, streaming: bool = False) -> Details | None:
        """Return what we know about a movie, or None.

        `streaming` asks for up-to-date streaming services. Without it, an old answer is
        fine, which saves lookups during the quiz. Old services are never returned.
        """
        if not self.key or not imdb_id:
            return None
        today = datetime.now(UTC).date()
        max_age = STREAMING_DAYS if streaming else POSTER_DAYS
        details = self._kept.get(imdb_id) or self._read(imdb_id)
        if details is None or details.age(today) > max_age:
            fetched = self._fetch(imdb_id, today)
            if fetched:
                self._save(imdb_id, fetched)
            details = fetched or details
        if details is None:
            return None
        self._kept[imdb_id] = details
        if details.age(today) > STREAMING_DAYS:
            details = replace(details, included=(), paid=())
        return details

    def _fetch(self, imdb_id: str, today: date) -> Details | None:
        if time.monotonic() < self._paused_until:
            return None
        request = urllib.request.Request(
            API_URL.format(imdb_id=imdb_id, country=self.country),
            headers={"X-API-Key": self.key, "User-Agent": "one-movie/0.1"},
        )
        try:
            with urllib.request.urlopen(
                request, timeout=TIMEOUT, context=secure_context()
            ) as response:
                return parse_show(json.load(response), self.country, today)
        except urllib.error.HTTPError as error:
            if error.code == 404:  # they do not have it; remember that
                return Details(today.isoformat())
            logging.warning("Streaming API answered %s", error.code)
        except Exception:
            logging.exception("Could not look up tt%s", imdb_id)
        self._paused_until = time.monotonic() + PAUSE_AFTER_FAILURE
        return None

    def _read(self, imdb_id: str) -> Details | None:
        if not database.is_configured():
            return None
        try:
            with database.connect() as db:
                db.run(SCHEMA)
                rows = db.run(
                    "SELECT details FROM movie_details WHERE imdb_id = ? AND country = ?",
                    (imdb_id, self.country),
                )
            return Details.from_text(rows[0][0]) if rows else None
        except Exception:
            logging.exception("Could not read saved details")
            return None

    def _save(self, imdb_id: str, details: Details) -> None:
        if not database.is_configured():
            return
        try:
            with database.connect() as db:
                db.run(
                    "INSERT INTO movie_details VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (imdb_id, country) DO UPDATE SET "
                    "fetched_on = excluded.fetched_on, details = excluded.details",
                    (imdb_id, self.country, details.fetched_on, details.to_text()),
                )
        except Exception:
            logging.exception("Could not save details")
