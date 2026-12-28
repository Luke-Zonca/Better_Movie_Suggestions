"""Pack what the live app needs into one small file, and fetch it on a new server.

The database is 1.5 GB because it holds every single rating, but those are only needed
for training. The bundle leaves them out. It is not committed to git, so a server
downloads it when the app starts.

Usage (writes data/app-bundle.zip):
    python -m recommender.bundle --dataset 32m
"""

import argparse
import hashlib
import io
import os
import sqlite3
import tempfile
import urllib.request
import zipfile
from contextlib import closing
from pathlib import Path

from recommender.datasets import DATASETS, FULL, Dataset, add_dataset_argument, require_file

BUNDLE_PATH = Path("data/app-bundle.zip")
URL_SETTING = "APP_BUNDLE_URL"
HASH_SETTING = "APP_BUNDLE_SHA256"
MAX_BUNDLE_BYTES = 200_000_000
# Which bundle is installed, so that a new one replaces it.
INSTALLED_PATH = Path("models/installed-bundle.txt")


def copy_without_ratings(source: Path, target: Path) -> None:
    """Copy the database, leaving its ratings table empty."""
    with closing(sqlite3.connect(target)) as conn:
        conn.execute("ATTACH ? AS full", (str(source),))
        for table, statement in conn.execute(
            "SELECT name, sql FROM full.sqlite_master WHERE type = 'table'"
        ).fetchall():
            conn.execute(statement)
            if table != "ratings":
                conn.execute(f"INSERT INTO main.{table} SELECT * FROM full.{table}")
        conn.commit()


def bundle_files(dataset: Dataset) -> dict[str, Path]:
    """Return the name of each file in the bundle, and where it belongs."""
    return {
        "movies.db": dataset.db_path,
        "item_item.npz": dataset.item_model_path,
        "als.npz": dataset.als_model_path,
    }


def build_bundle(dataset: Dataset, target: Path) -> str:
    """Write the bundle and return its SHA-256 hash."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        small_db = Path(folder) / "movies.db"
        copy_without_ratings(dataset.db_path, small_db)
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, path in bundle_files(dataset).items():
                bundle.write(small_db if name == "movies.db" else path, name)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def fetch_bundle(url: str, expected_hash: str, dataset: Dataset = FULL) -> None:
    """Download a bundle and put its files where the app looks for them.

    The hash proves the file is the one we built, so a changed download is refused.
    """
    with urllib.request.urlopen(url, timeout=60) as response:
        content = response.read(MAX_BUNDLE_BYTES)
    if hashlib.sha256(content).hexdigest() != expected_hash.strip().lower():
        raise ValueError("The downloaded bundle does not match APP_BUNDLE_SHA256.")
    with zipfile.ZipFile(io.BytesIO(content)) as bundle:
        for name, path in bundle_files(dataset).items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.read(name))


def fetch_if_configured() -> bool:
    """Fetch the bundle this server's settings name, unless it is already installed."""
    url, expected_hash = os.environ.get(URL_SETTING), os.environ.get(HASH_SETTING)
    if not url or not expected_hash:
        return False
    if INSTALLED_PATH.exists() and INSTALLED_PATH.read_text() == expected_hash:
        return False
    fetch_bundle(url, expected_hash)
    INSTALLED_PATH.write_text(expected_hash)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack the files the live app needs.")
    add_dataset_argument(parser)
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    require_file(parser, dataset.db_path, "load_data", args.dataset)
    require_file(parser, dataset.item_model_path, "similarity", args.dataset)
    require_file(parser, dataset.als_model_path, "als", args.dataset)
    digest = build_bundle(dataset, BUNDLE_PATH)
    print(f"Wrote {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1e6:.1f} MB)")
    print(f"{HASH_SETTING} = {digest}")


if __name__ == "__main__":
    main()
