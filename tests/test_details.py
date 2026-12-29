import json
import threading
from datetime import UTC, date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from recommender import details
from recommender.details import Details, DetailsFinder, Service, parse_show

TODAY = date(2026, 1, 10)


def option(kind, name, link="https://example.com/watch", **extra):
    return {"type": kind, "service": {"name": name}, "link": link, **extra}


SHOW = {
    "overview": "A robot learns to love.",
    "imageSet": {"verticalPoster": {"w360": "https://example.com/p.jpg"}},
    "streamingOptions": {
        "us": [
            option("subscription", "Netflix"),
            option("subscription", "Netflix"),  # once per video quality
            option("rent", "Apple TV"),
            option("buy", "Apple TV"),
            option("addon", "Prime Video", addon={"name": "MUBI"}),
            option("rent", "Netflix"),
            option("free", "Bad", link="javascript:alert(1)"),
        ],
        "gb": [option("subscription", "NOW")],
    },
}


@pytest.fixture
def api(monkeypatch, tmp_path):
    """A stand-in for the real API, which also counts lookups."""

    class Handler(BaseHTTPRequestHandler):
        status, calls = 200, []

        def do_GET(self):
            self.calls.append((self.path, self.headers["X-API-Key"]))
            self.send_response(self.status)
            self.end_headers()
            self.wfile.write(json.dumps(SHOW).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/shows/tt{{imdb_id}}?country={{country}}"
    monkeypatch.setattr(details, "API_URL", url)
    monkeypatch.setenv("STREAMING_API_KEY", "secret")
    monkeypatch.setenv("APP_DATABASE", str(tmp_path / "app.db"))
    monkeypatch.delenv("STREAMING_COUNTRY", raising=False)
    yield Handler
    server.shutdown()
    server.server_close()


def test_parse_show():
    found = parse_show(SHOW, "us", TODAY)
    assert found.poster == "https://example.com/p.jpg"
    assert [service.name for service in found.included] == ["Netflix"]
    assert [service.name for service in found.paid] == ["Apple TV", "MUBI on Prime Video"]
    assert Details.from_text(found.to_text()) == found


def test_parse_show_with_nothing_in_it():
    assert parse_show({}, "us", TODAY) == Details("2026-01-10")


def test_each_movie_is_looked_up_once(api):
    finder = DetailsFinder()
    assert finder.find("0000001").plot == "A robot learns to love."
    finder.find("0000001", streaming=True)
    DetailsFinder().find("0000001", streaming=True)  # after a restart
    assert api.calls == [("/shows/tt0000001?country=us", "secret")]


def test_old_services_are_refreshed_or_hidden(api):
    finder = DetailsFinder()
    old = (datetime.now(UTC).date() - timedelta(days=30)).isoformat()
    finder._kept["0000001"] = Details(old, "https://p", included=(Service("Gone", "https://g"),))

    assert finder.find("0000001").included == ()  # good enough for the quiz
    assert api.calls == []
    api.status = 500
    assert finder.find("0000001", streaming=True).included == ()
    finder._paused_until = 0
    api.status = 200
    assert finder.find("0000001", streaming=True).included[0].name == "Netflix"


def test_failing_api_is_left_alone_for_a_while(api):
    api.calls.clear()
    api.status = 429  # used up this month's lookups
    finder = DetailsFinder()
    assert finder.find("0000001") is None
    assert finder.find("0000002") is None
    assert len(api.calls) == 1


def test_unknown_movie_is_remembered(api):
    api.calls.clear()
    api.status = 404
    finder = DetailsFinder()
    assert finder.find("0000009").poster == ""
    finder.find("0000009")
    assert len(api.calls) == 1


def test_broken_database_does_not_matter(api, monkeypatch):
    monkeypatch.setenv("APP_DATABASE", "/no/such/folder/app.db")
    assert DetailsFinder().find("0000001").poster


def test_off_without_a_key(monkeypatch):
    monkeypatch.delenv("STREAMING_API_KEY", raising=False)
    assert DetailsFinder().find("0000001") is None
