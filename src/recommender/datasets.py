"""Where each MovieLens dataset lives, and the settings that depend on its size."""

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Dataset:
    csv_dir: Path
    db_path: Path
    item_model_path: Path
    als_model_path: Path
    min_ratings: int  # movies with fewer are never asked about or recommended
    prior_weight: float  # imaginary average ratings each movie starts with
    shrinkage: float  # the k in sim * n / (n + k)
    als_regularization: float  # keeps ALS factors small; grows with the dataset
    num_test_users: int
    use_als: bool  # recommend with ALS, where it beat the item-item model


SMALL = Dataset(
    csv_dir=Path("data/ml-latest-small"),
    db_path=Path("data/movies.db"),
    item_model_path=Path("models/item_item.npz"),
    als_model_path=Path("models/als.npz"),
    min_ratings=20,
    prior_weight=500,
    shrinkage=100,
    als_regularization=10,
    num_test_users=122,  # a fifth of all users
    use_als=False,
)

# iCloud skips anything ending in ".nosync". Without it, a project on the Desktop
# would upload several GB.
FULL = Dataset(
    csv_dir=Path("data/large.nosync/ml-32m"),
    db_path=Path("data/large.nosync/movies-32m.db"),
    item_model_path=Path("models/item_item_32m.npz"),
    als_model_path=Path("models/als_32m.npz"),
    min_ratings=100,
    prior_weight=50_000,
    shrinkage=1000,
    als_regularization=100,
    num_test_users=2000,
    use_als=True,
)

DATASETS = {"small": SMALL, "32m": FULL}


def best_available() -> Dataset | None:
    """Return the largest dataset that is loaded and trained, or None."""
    for dataset in (FULL, SMALL):
        needed = [dataset.db_path, dataset.item_model_path]
        if dataset.use_als:
            needed.append(dataset.als_model_path)
        if all(path.exists() for path in needed):
            return dataset
    return None


def add_dataset_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset", choices=DATASETS, default="small", help="which MovieLens data to use"
    )


def require_file(parser: argparse.ArgumentParser, path: Path, module: str, name: str) -> None:
    """Stop with instructions if a file from an earlier step is missing."""
    if not path.exists():
        parser.error(f"{path} not found; run: python -m recommender.{module} --dataset {name}")
