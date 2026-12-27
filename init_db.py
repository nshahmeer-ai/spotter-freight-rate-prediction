"""Initialize local SQLite metadata from training-only input data. Never copy raw records."""

import argparse, sqlite3, math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "app_data" / "freight.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS cities (
    name TEXT PRIMARY KEY COLLATE NOCASE,
    latitude REAL NOT NULL CHECK(latitude BETWEEN -90 AND 90),
    longitude REAL NOT NULL CHECK(longitude BETWEEN -180 AND 180)
);
CREATE TABLE IF NOT EXISTS route_stats (
    pickup TEXT NOT NULL COLLATE NOCASE REFERENCES cities(name),
    delivery TEXT NOT NULL COLLATE NOCASE REFERENCES cities(name),
    median_miles REAL NOT NULL CHECK(median_miles > 0),
    observations INTEGER NOT NULL CHECK(observations > 0),
    PRIMARY KEY(pickup, delivery)
);
CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    pickup TEXT NOT NULL, delivery TEXT NOT NULL, distance_miles REAL NOT NULL CHECK(distance_miles>0),
    equipment TEXT NOT NULL, weight_lb REAL NOT NULL CHECK(weight_lb>0), shipment_date TEXT NOT NULL,
    pickup_lat REAL NOT NULL, pickup_lon REAL NOT NULL, delivery_lat REAL NOT NULL, delivery_lon REAL NOT NULL,
    pickup_source TEXT NOT NULL, delivery_source TEXT NOT NULL,
    estimated_rate REAL NOT NULL CHECK(estimated_rate>0), rate_per_mile REAL NOT NULL CHECK(rate_per_mile>0),
    actual_rate REAL CHECK(actual_rate>0), absolute_error REAL CHECK(absolute_error>=0),
    absolute_pct_error REAL CHECK(absolute_pct_error>=0), model TEXT NOT NULL
);
"""


def connect(path=DEFAULT_DB):
    c = sqlite3.connect(path, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c


def initialize(path=DEFAULT_DB, source=ROOT / "data" / "train_test.csv"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "pickup",
        "delivery",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
    ]
    frame = pd.read_csv(source, usecols=cols)
    locations = []
    for side in ("pickup", "delivery"):
        g = frame[[side, side + "_lat", side + "_lon"]].copy()
        g.columns = ["name", "latitude", "longitude"]
        g = g[g.latitude.between(-90, 90) & g.longitude.between(-180, 180) & g.name.notna()]
        locations.append(g)
    coords = (
        pd.concat(locations, ignore_index=True)
        .groupby("name", sort=True)[["latitude", "longitude"]]
        .median()
        .reset_index()
    )
    good = frame[
        frame.distance.gt(0)
        & frame.distance.map(math.isfinite)
        & frame.pickup.isin(coords.name)
        & frame.delivery.isin(coords.name)
    ]
    lanes = (
        good.groupby(["pickup", "delivery"], sort=True)
        .distance.agg(["median", "size"])
        .reset_index()
    )
    c = connect(path)
    try:
        c.executescript(SCHEMA)
        with c:
            c.execute("DELETE FROM route_stats")
            c.execute("DELETE FROM cities")
            c.executemany(
                "INSERT INTO cities(name,latitude,longitude) VALUES (?,?,?)",
                coords.itertuples(index=False, name=None),
            )
            c.executemany(
                "INSERT INTO route_stats(pickup,delivery,median_miles,observations) VALUES (?,?,?,?)",
                lanes.itertuples(index=False, name=None),
            )
        return {
            "cities": len(coords),
            "directed_routes": len(lanes),
            "history": c.execute("SELECT count(*) FROM prediction_history").fetchone()[0],
        }
    finally:
        c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--source", type=Path, default=ROOT / "data" / "train_test.csv")
    a = p.parse_args()
    print(initialize(a.db, a.source))
