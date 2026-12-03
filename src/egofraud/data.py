"""Load the SNAP Bitcoin trust networks and turn ratings into fraud labels.

Each row is "src rated dst" with a score in [-10, 10] and a timestamp. People on
these OTC platforms rate whoever they traded with, so an edge is our stand-in for
one transaction. The sign of the rating is only used for the label; the graph the
features see is unsigned.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DATASETS = {"otc": "soc-sign-bitcoinotc.csv.gz", "alpha": "soc-sign-bitcoinalpha.csv.gz"}
URL = "https://snap.stanford.edu/data/{}"


def load(name: str) -> pd.DataFrame:
    path = RAW / DATASETS[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m egofraud.download` first")
    df = pd.read_csv(path, names=["src", "dst", "rating", "t"])
    df["t"] = pd.to_datetime(df["t"], unit="s")
    return df


def label_users(ratings: pd.DataFrame, min_ratings: int = 1) -> pd.Series:
    """1 = fraudulent, 0 = normal, from the ratings a user *received*.

    fraudulent: mean received rating < 0
    normal:     every received rating > 0
    Users with mixed-but-positive-on-average ratings, or fewer than `min_ratings`
    received ratings, stay unlabelled. The same minimum applies to both classes so
    the label rule can't hand the classifier a degree threshold for free.
    """
    g = ratings.groupby("dst")["rating"].agg(["count", "mean", "min"])
    g = g[g["count"] >= min_ratings]
    y = pd.Series(pd.NA, index=g.index, dtype="Int64")
    y[g["mean"] < 0] = 1
    y[g["min"] > 0] = 0
    return y.dropna().astype(int).rename("fraud")


def temporal_split(ratings: pd.DataFrame, quantile: float = 0.6):
    """Edges before the cutoff build the graph; ratings after it decide the label.

    Only users who appear in the past graph and receive at least one later rating
    are kept, so the classifier predicts *future* bad ratings from *past* structure.
    """
    cutoff = ratings["t"].quantile(quantile)
    past, future = ratings[ratings["t"] < cutoff], ratings[ratings["t"] >= cutoff]
    y = label_users(future)
    seen = set(past["src"]) | set(past["dst"])
    y = y[y.index.isin(seen)]
    return past, y, cutoff
