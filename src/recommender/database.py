"""The online database, for the few things the live app has to keep.

APP_DATABASE says where: a postgresql:// address on the live site, or the path of a
SQLite file on your own computer. The free hosting wipes its disk, so without this
nothing is kept. FEEDBACK_DATABASE, the setting's first name, still works.
"""

import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

SETTINGS = ("APP_DATABASE", "FEEDBACK_DATABASE")


def address() -> str | None:
    return next((os.environ[name] for name in SETTINGS if os.environ.get(name)), None)


def is_configured() -> bool:
    return address() is not None


class Database:
    """Runs the same SQL on Postgres and SQLite. Write "?" where a value goes."""

    def __init__(self, connection, mark: str) -> None:
        self._cursor = connection.cursor()
        self._mark = mark

    def run(self, sql: str, values: Sequence = ()) -> list[tuple]:
        """Run one statement and return its rows, if it gives any."""
        self._cursor.execute(sql.replace("?", self._mark), values)
        return self._cursor.fetchall() if self._cursor.description else []

    def run_many(self, sql: str, rows: Sequence[Sequence]) -> None:
        self._cursor.executemany(sql.replace("?", self._mark), rows)


@contextmanager
def connect() -> Iterator[Database]:
    """Open the database. Changes are saved at the end, or undone after an error."""
    where = address()
    if where is None:
        raise RuntimeError("APP_DATABASE is not set")
    if where.startswith(("postgresql://", "postgres://")):
        import psycopg  # only the live site needs it

        # Hosted databases share connections, which prepared statements do not survive.
        connection = psycopg.connect(where, connect_timeout=10, prepare_threshold=None)
        mark = "%s"
    else:
        connection, mark = sqlite3.connect(where), "?"
    try:
        yield Database(connection, mark)
        connection.commit()
    finally:
        connection.close()
