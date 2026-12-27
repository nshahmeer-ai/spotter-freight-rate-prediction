"""Optional local-only Spotter freight-rate interactive demo. No network services."""

from pathlib import Path
from datetime import date
import argparse, os, json, math
import joblib, pandas as pd
from catboost import Pool
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from contextlib import closing
from init_db import DEFAULT_DB, connect, initialize

ROOT = Path(__file__).resolve().parent
MODEL = joblib.load(ROOT / "outputs/final_model.joblib")
CALIBRATION = json.loads((ROOT / "outputs/empirical_ranges.json").read_text())
DB_PATH = Path(os.environ.get("FREIGHT_DB_PATH", str(DEFAULT_DB)))
if not DB_PATH.is_file():
    initialize(DB_PATH)
EQUIPMENT = sorted(MODEL.builder.weight_by_equipment)
app = FastAPI(
    title="Freight Rate Estimator — local demo", docs_url=None, redoc_url=None, openapi_url=None
)
REACT_DIST = ROOT / "web" / "dist"
WEB_ROOT = REACT_DIST if (REACT_DIST / "index.html").is_file() else ROOT / "web"
app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")


class Shipment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pickup: str = Field(min_length=1, max_length=100)
    delivery: str = Field(min_length=1, max_length=100)
    distance: float = Field(gt=0, allow_inf_nan=False)
    equipment: str
    weight: float = Field(gt=0, allow_inf_nan=False)
    date: date
    pickup_lat: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    pickup_lon: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    delivery_lat: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    delivery_lon: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    actual_rate: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def location(name, lat, lon, role):
    name = name.strip()
    if not name:
        raise ValueError(f"{role.capitalize()} city is required.")
    with closing(connect(DB_PATH)) as c:
        row = c.execute(
            "SELECT name,latitude,longitude FROM cities WHERE name=? COLLATE NOCASE", (name,)
        ).fetchone()
    known = row["name"] if row else None
    if (lat is None) != (lon is None):
        raise ValueError(f"Enter both latitude and longitude for {role}, or neither.")
    if known:
        point = {"lat": row["latitude"], "lon": row["longitude"]}
        if lat is not None and (abs(lat - point["lat"]) > 1e-5 or abs(lon - point["lon"]) > 1e-5):
            raise ValueError(
                f"{role.capitalize()} coordinates differ from the training lookup for {known}; leave coordinate fields blank to use the known location."
            )
        return known, point["lat"], point["lon"], "training lookup"
    if lat is None:
        raise ValueError(
            f"New {role} city requires both latitude and longitude; coordinates cannot be inferred."
        )
    return name, lat, lon, "user supplied"


def explain_point(frame, distance, estimate):
    # CatBoost trained on raw dollars per mile, so scaling SHAP contributions by miles
    # gives an additive decomposition of the USD estimate for this specific input.
    features = MODEL.builder.transform(frame)
    pool = Pool(features, cat_features=[c for c in ("equipment",) if c in features])
    values = MODEL.model.get_feature_importance(pool, type="ShapValues")[0]
    baseline = float(values[-1]) * distance
    contributions = [
        {"feature": name, "value_usd": float(v) * distance}
        for name, v in zip(features.columns, values[:-1])
    ]
    reconstructed = baseline + sum(r["value_usd"] for r in contributions)
    if not math.isclose(reconstructed, estimate, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("Additive local explanation did not reconstruct the model estimate.")
    return {
        "baseline_usd": baseline,
        "contributions": sorted(contributions, key=lambda r: abs(r["value_usd"]), reverse=True),
        "reconstructed_usd": reconstructed,
        "absolute_additivity_error_usd": abs(reconstructed - estimate),
        "note": "Model attribution in USD for this input, not a causal effect or quote guarantee.",
    }


def estimate(x: Shipment, persist=True, with_explanation=True):
    if x.equipment not in EQUIPMENT:
        raise ValueError("Select an equipment type from the training-supported list.")
    p, plat, plon, ps = location(x.pickup, x.pickup_lat, x.pickup_lon, "pickup")
    d, dlat, dlon, ds = location(x.delivery, x.delivery_lat, x.delivery_lon, "delivery")
    frame = pd.DataFrame(
        [
            {
                "pickup": p,
                "delivery": d,
                "distance": x.distance,
                "equipment": x.equipment,
                "weight": x.weight,
                "date": x.date.isoformat(),
                "pickup_lat": plat,
                "pickup_lon": plon,
                "delivery_lat": dlat,
                "delivery_lon": dlon,
            }
        ]
    )
    estimate = float(MODEL.predict(frame)[0])
    out = {
        "estimated_rate": estimate,
        "rate_per_mile": estimate / x.distance,
        "currency": "USD",
        "coordinate_source": {"pickup": ps, "delivery": ds},
        "model": MODEL.name,
        "comparison": None,
        "warnings": [],
    }
    if ps == "user supplied" or ds == "user supplied":
        out["warnings"].append(
            "At least one city was unseen during training. The model uses supplied coordinates; actual error remains unknown."
        )
    if x.date > date(2025, 10, 31) or x.date < date(2025, 1, 1):
        out["warnings"].append(
            "The date is outside the labeled training period (January–October 2025). This is an extrapolated estimate, not a verified price."
        )
    if x.actual_rate is not None:
        delta = estimate - x.actual_rate
        out["comparison"] = {
            "actual_rate": x.actual_rate,
            "signed_error": delta,
            "absolute_error": abs(delta),
            "absolute_pct_error": 100 * abs(delta) / x.actual_rate,
        }
    group = "cold_city" if ps == "user supplied" or ds == "user supplied" else "familiar"
    q = CALIBRATION["early_groups"][group]["radius_usd"]
    with closing(connect(DB_PATH)) as c:
        lane = c.execute(
            "SELECT observations FROM route_stats WHERE pickup=? COLLATE NOCASE AND delivery=? COLLATE NOCASE",
            (p, d),
        ).fetchone()
    out["input_monitoring"] = {
        "unseen_city": group == "cold_city",
        "unseen_lane": lane is None,
        "training_lane_observations": int(lane["observations"]) if lane else 0,
    }
    out["range"] = {
        "low_usd": max(0, estimate - q),
        "high_usd": estimate + q,
        "radius_usd": q,
        "nominal_empirical_coverage": CALIBRATION["nominal_empirical_coverage"],
        "calibration_group": group,
        "later_diagnostic_coverage": CALIBRATION["later_diagnostic"][group]["empirical_coverage"],
        "note": "Early residual empirical range; not a guaranteed prediction interval.",
    }
    if with_explanation:
        out["explanation"] = explain_point(frame, x.distance, estimate)
    if not persist:
        return out
    comp = out["comparison"]
    with closing(connect(DB_PATH)) as c:
        with c:
            cur = c.execute(
                """INSERT INTO prediction_history(pickup,delivery,distance_miles,equipment,weight_lb,shipment_date,
                pickup_lat,pickup_lon,delivery_lat,delivery_lon,pickup_source,delivery_source,estimated_rate,rate_per_mile,
                actual_rate,absolute_error,absolute_pct_error,model) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    p,
                    d,
                    x.distance,
                    x.equipment,
                    x.weight,
                    x.date.isoformat(),
                    plat,
                    plon,
                    dlat,
                    dlon,
                    ps,
                    ds,
                    estimate,
                    estimate / x.distance,
                    comp["actual_rate"] if comp else None,
                    comp["absolute_error"] if comp else None,
                    comp["absolute_pct_error"] if comp else None,
                    MODEL.name,
                ),
            )
            out["history_id"] = cur.lastrowid
    return out


@app.get("/")
def index():
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/api/options")
def options():
    with closing(connect(DB_PATH)) as c:
        cities = [r["name"] for r in c.execute("SELECT name FROM cities ORDER BY name")]
    return {"cities": cities, "equipment": EQUIPMENT, "model": MODEL.name}


@app.get("/api/route-distance")
def route_distance(pickup: str, delivery: str):
    with closing(connect(DB_PATH)) as c:
        row = c.execute(
            "SELECT median_miles,observations FROM route_stats WHERE pickup=? COLLATE NOCASE AND delivery=? COLLATE NOCASE",
            (pickup.strip(), delivery.strip()),
        ).fetchone()
    if row is None:
        return {
            "available": False,
            "distance_miles": None,
            "observations": 0,
            "source": "No observed training lane; enter road miles manually.",
        }
    return {
        "available": True,
        "distance_miles": float(row["median_miles"]),
        "observations": int(row["observations"]),
        "source": "Historical median observed road miles in training data; editable, not live routing.",
    }


@app.get("/api/benchmark")
def benchmark():
    table = ROOT / "outputs" / "benchmark_all_models_pooled.csv"
    summary = ROOT / "outputs" / "benchmark_all_models_summary.json"
    if not table.is_file() or not summary.is_file():
        return {
            "available": False,
            "rows": [],
            "note": "Benchmark results are not present; no runtime training.",
        }
    rows = pd.read_csv(table)
    early = rows[rows.scenario.isin(["early_temporal", "early_cold_city"])]
    return {
        "available": True,
        "rows": early.to_dict("records"),
        "summary": json.loads(summary.read_text()),
        "note": "Early held-out pooled model comparison. Fixed CPU fit + predict wall times; concurrency/hardware affect timings. Read-only benchmark, no model switching.",
    }


@app.get("/api/history")
def history(limit: int = 20):
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="History limit must be from 1 to 100.")
    with closing(connect(DB_PATH)) as c:
        rows = c.execute(
            """SELECT id,created_at,pickup,delivery,distance_miles,equipment,weight_lb,shipment_date,
           estimated_rate,rate_per_mile,actual_rate,absolute_error,absolute_pct_error,model,
           (pickup_source='user supplied' OR delivery_source='user supplied') AS unseen_city,
           NOT EXISTS(SELECT 1 FROM route_stats r WHERE r.pickup=prediction_history.pickup COLLATE NOCASE
           AND r.delivery=prediction_history.delivery COLLATE NOCASE) AS unseen_lane
           FROM prediction_history ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        monitor = c.execute(
            """SELECT COUNT(*) AS total_predictions,COUNT(actual_rate) AS quote_entered_rows,
             AVG(absolute_error) AS quote_entered_mae_usd,
             COALESCE(SUM(pickup_source='user supplied' OR delivery_source='user supplied'),0) AS unseen_city_rows,
             COALESCE(SUM(NOT EXISTS(SELECT 1 FROM route_stats r WHERE r.pickup=prediction_history.pickup COLLATE NOCASE AND r.delivery=prediction_history.delivery COLLATE NOCASE)),0) AS unseen_lane_rows
             FROM prediction_history"""
        ).fetchone()
        needing = c.execute(
            """SELECT pickup,delivery,COUNT(*) AS records FROM prediction_history h
          WHERE NOT EXISTS(SELECT 1 FROM route_stats r WHERE r.pickup=h.pickup COLLATE NOCASE AND r.delivery=h.delivery COLLATE NOCASE)
          GROUP BY pickup,delivery ORDER BY records DESC,pickup,delivery LIMIT 10"""
        ).fetchall()
    return {
        "history": [dict(r) for r in rows],
        "monitoring": {
            **dict(monitor),
            "routes_needing_data": [dict(r) for r in needing],
            "note": "Only local saved estimates; quote-entered MAE is not representative model validation.",
        },
    }


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shipment: Shipment
    alternate_equipment: str | None = None
    alternate_weight: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    alternate_distance: float | None = Field(default=None, gt=0, allow_inf_nan=False)


@app.post("/api/compare")
def compare(s: Scenario):
    delta = {
        k: v
        for k, v in {
            "equipment": s.alternate_equipment,
            "weight": s.alternate_weight,
            "distance": s.alternate_distance,
        }.items()
        if v is not None
    }
    if not delta:
        raise HTTPException(
            status_code=422, detail="Enter at least one alternate equipment, weight or distance."
        )
    try:
        base = s.shipment.model_copy(update={"actual_rate": None})
        alternate = base.model_copy(update=delta)
        first = estimate(base, persist=False, with_explanation=False)
        second = estimate(alternate, persist=False, with_explanation=False)
        return {
            "baseline": first,
            "alternate": second,
            "delta_usd": second["estimated_rate"] - first["estimated_rate"],
            "baseline_inputs": base.model_dump(mode="json"),
            "alternate_inputs": alternate.model_dump(mode="json"),
            "saved": False,
            "note": "What-if comparison, not actual quote or causal guarantee; no history written.",
        }
    except ValueError as ex:
        raise HTTPException(status_code=422, detail=str(ex)) from ex


@app.post("/api/estimate")
def predict(x: Shipment):
    try:
        return estimate(x)
    except ValueError as ex:
        raise HTTPException(status_code=422, detail=str(ex)) from ex


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")
