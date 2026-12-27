"""Read a Letterboxd export and match its films to MovieLens movies.

Everything happens in memory. The export is never written to disk or to the
database.
"""

import io
import re
import sqlite3
import unicodedata
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import pandas as pd

RATED_FILE = "ratings.csv"
WATCHED_FILE = "watched.csv"
FILM_COLUMNS = ["Name", "Year"]
# Exports keep removed entries in these folders, under the same file names.
IGNORED_FOLDERS = {"deleted", "orphaned"}
# A real ratings file is far below this. Guards against a malicious upload that
# unpacks to something enormous.
MAX_FILE_BYTES = 20_000_000

# With fewer ratings than this, someone's average says little about them, so a
# fixed cutoff decides what counts as liked.
MIN_RATINGS_FOR_AVERAGE = 10
DEFAULT_LIKED_RATING = 3.5

# Letterboxd and MovieLens sometimes disagree on a film's year by one.
YEAR_TOLERANCE = 1

# MovieLens moves these to the end: "Matrix, The", "Dolce Vita, La".
ARTICLES = "The|A|An|La|Le|Les|L'|Il|Lo|I|Gli|El|Los|Las|Der|Die|Das|Den|Det|De|Un|Une|Una|Ein|Eine"
MOVED_ARTICLE = re.compile(rf"^(.*), ({ARTICLES})$", re.IGNORECASE)
IN_PARENTHESES = re.compile(r"\(([^()]*)\)")


class ExportError(ValueError):
    """The upload is not a usable Letterboxd export. The message is for the user."""


@dataclass(frozen=True)
class Film:
    name: str
    year: int | None

    def __str__(self) -> str:
        return f"{self.name} ({self.year})" if self.year else self.name


@dataclass(frozen=True)
class Export:
    ratings: dict[Film, float]
    watched: frozenset[Film]  # includes every rated film


@dataclass(frozen=True)
class TasteProfile:
    """What an export tells us, in MovieLens movie ids."""

    liked: dict[int, bool]  # the same shape as the quiz answers
    watched: frozenset[int]  # never recommend these
    unmatched: tuple[Film, ...]
    num_films: int

    @property
    def match_rate(self) -> float:
        if self.num_films == 0:
            return 0.0
        return 1 - len(self.unmatched) / self.num_films


# --- Reading the export ---


def read_export(source: Path | BinaryIO) -> Export:
    """Read an export: a zip (path or uploaded file) or an unzipped folder.

    macOS often unzips downloads by itself, which is why folders are accepted.
    """
    if isinstance(source, Path) and source.is_dir():
        files = _read_folder(source)
    else:
        files = _read_zip(source)
    if not files:
        raise ExportError(f"No {RATED_FILE} or {WATCHED_FILE} found in the export.")

    ratings: dict[Film, float] = {}
    if RATED_FILE in files:
        table = _read_table(files[RATED_FILE], RATED_FILE, [*FILM_COLUMNS, "Rating"])
        values = pd.to_numeric(table["Rating"], errors="coerce")
        for film, rating in zip(_films(table), values):
            if 0.5 <= rating <= 5:  # also False for a blank rating
                ratings[film] = float(rating)

    watched = set(ratings)
    if WATCHED_FILE in files:
        watched |= set(_films(_read_table(files[WATCHED_FILE], WATCHED_FILE, FILM_COLUMNS)))
    return Export(ratings, frozenset(watched))


def _read_folder(folder: Path) -> dict[str, bytes]:
    files = {}
    for name in (RATED_FILE, WATCHED_FILE):
        path = folder / name
        if path.is_file():
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ExportError(f"{name} is too large to be a Letterboxd export.")
            files[name] = path.read_bytes()
    return files


def _read_zip(source: Path | BinaryIO) -> dict[str, bytes]:
    files = {}
    try:
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                path = PurePosixPath(info.filename)
                if path.name not in (RATED_FILE, WATCHED_FILE):
                    continue
                if IGNORED_FOLDERS & set(path.parts):
                    continue
                if info.file_size > MAX_FILE_BYTES:
                    raise ExportError(f"{path.name} is too large to be a Letterboxd export.")
                files[path.name] = archive.read(info)
    except (zipfile.BadZipFile, RuntimeError) as error:  # RuntimeError: has a password
        raise ExportError("That file is not a readable zip. Upload the export as is.") from error
    return files


def _read_table(content: bytes, name: str, columns: list[str]) -> pd.DataFrame:
    try:
        # Everything stays text, so films called "1917" or "NA" survive.
        table = pd.read_csv(
            io.BytesIO(content), dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ExportError(f"{name} could not be read as a CSV file.") from error
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ExportError(
            f"{name} has no column named {', '.join(missing)}. "
            f"It has: {', '.join(table.columns)}."
        )
    return table


def _films(table: pd.DataFrame) -> list[Film]:
    return [
        Film(name.strip(), int(year) if year.strip().isdecimal() else None)
        for name, year in zip(table["Name"], table["Year"])
    ]


# --- Matching titles ---


def normalize(title: str) -> str:
    """Reduce a title to lowercase letters and digits, with its article in front.

    "Amélie" -> "amelie", "Matrix, The" -> "thematrix", "WALL·E" -> "walle".
    """
    title = MOVED_ARTICLE.sub(r"\2 \1", title.strip())
    # NFKD splits accented letters into a plain letter plus an accent mark, which
    # isalnum() then drops. casefold() is a more thorough lower().
    title = unicodedata.normalize("NFKD", title).casefold()
    title = title.replace("&", "and").replace("colour", "color")
    return "".join(character for character in title if character.isalnum())


def display_title(title: str, year: int | None) -> str:
    """Write a MovieLens title the way people do.

    "Good, the Bad and the Ugly, The (Buono, il brutto, il cattivo, Il)", 1966 becomes
    "The Good, the Bad and the Ugly (1966)".
    """
    main = title.split(" (")[0]
    if main.lower().endswith(" or"):  # "Birdman: Or (The Unexpected Virtue of Ignorance)"
        main = title
    # "L'" is the one article that takes no space after it.
    main = MOVED_ARTICLE.sub(r"\2 \1", main).replace("L' ", "L'")
    return f"{main} ({year})" if year else main


def title_keys(title: str) -> set[str]:
    """Return every normalized form of a MovieLens title.

    "Seven (a.k.a. Se7en)" can be found as "seven" or "se7en".
    """
    main = IN_PARENTHESES.sub("", title)
    alternatives = [
        re.sub(r"^a\.?k\.?a\.?\s+", "", text, flags=re.IGNORECASE)
        for text in IN_PARENTHESES.findall(title)
    ]
    keys = {normalize(form) for form in [title, main, *alternatives]}
    return keys - {""}


def partial_keys(title: str) -> set[str]:
    """Return normalized pieces of a long title, for a cautious second attempt.

    "Star Wars: Episode V - The Empire Strikes Back" is just "The Empire Strikes
    Back" on Letterboxd, and Episode IV is just "Star Wars".
    """
    main = IN_PARENTHESES.sub("", title)
    pieces = [main.split(":")[0]] if ":" in main else []
    if " - " in main:
        pieces.append(main.split(" - ")[-1])
    return {normalize(piece) for piece in pieces} - {""}


@dataclass(frozen=True)
class _Candidate:
    movie_id: int
    year: int | None
    num_ratings: int


class TitleMatcher:
    """Finds the MovieLens movie for a Letterboxd film."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._by_key: dict[str, list[_Candidate]] = defaultdict(list)
        self._by_partial_key: dict[str, list[_Candidate]] = defaultdict(list)
        rows = conn.execute(
            "SELECT m.movie_id, m.title, m.year, COALESCE(s.num_ratings, 0) "
            "FROM movies m LEFT JOIN movie_stats s ON s.movie_id = m.movie_id"
        )
        for movie_id, title, year, num_ratings in rows:
            candidate = _Candidate(movie_id, year, num_ratings)
            for key in title_keys(title):
                self._by_key[key].append(candidate)
            for key in partial_keys(title):
                self._by_partial_key[key].append(candidate)

    def match(self, film: Film) -> list[int]:
        """Return the matching movie ids, most-rated first. Empty if none.

        There can be several because MovieLens lists a few films twice.
        """
        key = normalize(film.name)
        found = _closest_year(self._by_key.get(key, []), film.year)
        if not found:
            # Part of a title is weak evidence, so insist on the exact year and on
            # there being only one possibility.
            partial = self._by_partial_key.get(key, [])
            found = [c for c in partial if film.year is not None and c.year == film.year]
            if len(found) > 1:
                return []
        found = sorted(found, key=lambda candidate: -candidate.num_ratings)
        return [candidate.movie_id for candidate in found]


def _closest_year(candidates: list[_Candidate], year: int | None) -> list[_Candidate]:
    """Keep the candidates from the right year, or failing that, one year off."""
    if year is not None:
        for distance in range(YEAR_TOLERANCE + 1):
            found = [
                c for c in candidates if c.year is not None and abs(c.year - year) == distance
            ]
            if found:
                return found
        candidates = [c for c in candidates if c.year is None]
    # One side has no year, so accept the title only if nothing else shares it.
    return candidates if len(candidates) == 1 else []


# --- Turning ratings into a taste profile ---


def liked_movies(
    ratings: Mapping[int, float], all_ratings: Iterable[float] | None = None
) -> dict[int, bool]:
    """Turn star ratings into liked (True) or not (False).

    A rating is compared to the user's own average, because 3.5 stars is praise
    from a harsh critic and a shrug from a generous one. `all_ratings` can include
    films that were not matched, which still say something about that average.

    Counting a 5 for more than a 4 was tried, and made no measurable difference.
    """
    values = list(ratings.values() if all_ratings is None else all_ratings)
    if len(values) >= MIN_RATINGS_FOR_AVERAGE:
        cutoff = sum(values) / len(values)
    else:
        cutoff = DEFAULT_LIKED_RATING
    return {movie_id: rating >= cutoff for movie_id, rating in ratings.items()}


def build_profile(export: Export, matcher: TitleMatcher) -> TasteProfile:
    """Match an export to MovieLens and turn it into a taste profile."""
    ratings: dict[int, float] = {}
    watched: set[int] = set()
    unmatched = []
    for film in sorted(export.watched, key=str):
        movie_ids = matcher.match(film)
        if not movie_ids:
            unmatched.append(film)
            continue
        watched.update(movie_ids)  # every copy, so a duplicate is never recommended
        if film in export.ratings:
            ratings[movie_ids[0]] = export.ratings[film]

    return TasteProfile(
        liked=liked_movies(ratings, export.ratings.values()),
        watched=frozenset(watched),
        unmatched=tuple(unmatched),
        num_films=len(export.watched),
    )
