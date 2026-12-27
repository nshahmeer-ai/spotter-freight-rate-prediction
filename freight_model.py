"""Freight-rate estimation using a repeatable chart-compatible feature contract."""

from __future__ import annotations
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

CORE = ("pickup", "delivery", "distance", "equipment", "weight", "date")
CATS = ["pickup", "delivery", "equipment", "lane"]
MONTH_FEATURES = ["year_sin", "year_cos"]
SEED = 2025


def _clean_city(s):
    return (
        s.astype("string").fillna("__MISSING__").str.strip().replace("", "__MISSING__").astype(str)
    )


def validate_core(frame):
    absent = [k for k in CORE if k not in frame]
    if absent:
        raise ValueError(f"Missing required features: {absent}")
    date = pd.to_datetime(frame.date, errors="coerce", format="%Y-%m-%d")
    distance = pd.to_numeric(frame.distance, errors="coerce")
    if date.isna().any():
        raise ValueError("All input date values must be valid YYYY-MM-DD dates")
    if (~np.isfinite(distance) | (distance <= 0)).any():
        raise ValueError("Distance must be finite and positive")
    return date, distance.astype(float)


class FeatureBuilder:
    """Learn cleanup statistics and city-coordinate lookup on training rows only.
    Coordinates in unlabeled validation are not consumed. Chart rows use identical logic.
    """

    def __init__(self, annual=False, extended=False, raw_geo=False, geo_only=False):
        self.annual = annual
        self.extended = extended
        self.raw_geo = raw_geo
        self.geo_only = geo_only

    def fit(self, frame):
        validate_core(frame)
        eq = _clean_city(frame.equipment)
        weight = pd.to_numeric(frame.weight, errors="coerce")
        valid = weight.where(np.isfinite(weight) & (weight > 0))
        self.global_weight = float(valid.median())
        if not np.isfinite(self.global_weight):
            raise ValueError("No valid positive training weight")
        self.weight_by_equipment = valid.groupby(eq).median().dropna().to_dict()
        geo = []
        for prefix in ("pickup", "delivery"):
            cols = [prefix + "_lat", prefix + "_lon"]
            if all(c in frame for c in cols):
                g = pd.DataFrame(
                    {
                        "city": _clean_city(frame[prefix]),
                        "lat": pd.to_numeric(frame[cols[0]], errors="coerce"),
                        "lon": pd.to_numeric(frame[cols[1]], errors="coerce"),
                    }
                )
                g = g[g.lat.between(-90, 90) & g.lon.between(-180, 180) & g.city.ne("__MISSING__")]
                geo.append(g)
        self.geography = (
            pd.concat(geo, ignore_index=True)
            .groupby("city")[["lat", "lon"]]
            .median()
            .to_dict("index")
            if geo
            else {}
        )
        self.seen_pickup = set(_clean_city(frame.pickup))
        self.seen_delivery = set(_clean_city(frame.delivery))
        self.seen_lane = set(_clean_city(frame.pickup) + " → " + _clean_city(frame.delivery))
        return self

    def transform(self, frame):
        date, dist = validate_core(frame)
        p = _clean_city(frame.pickup)
        d = _clean_city(frame.delivery)
        e = _clean_city(frame.equipment)
        x = pd.DataFrame(index=frame.index)
        x["pickup"] = p
        x["delivery"] = d
        x["equipment"] = e
        x["lane"] = p + " → " + d
        x["distance_miles"] = dist
        x["log_distance"] = np.log(dist)
        w = pd.to_numeric(frame.weight, errors="coerce")
        invalid = ~np.isfinite(w) | (w <= 0)
        x["weight_missing_or_nonpositive"] = invalid.astype(int)
        fill = e.map(self.weight_by_equipment).fillna(self.global_weight)
        x["weight_klb"] = w.where(~invalid, fill) / 1000
        dow = date.dt.dayofweek
        x["weekday_sin"] = np.sin(2 * np.pi * dow / 7)
        x["weekday_cos"] = np.cos(2 * np.pi * dow / 7)
        x["is_weekend"] = (dow >= 5).astype(int)
        dom = (date.dt.day - 1) / date.dt.days_in_month
        x["monthday_sin"] = np.sin(2 * np.pi * dom)
        x["monthday_cos"] = np.cos(2 * np.pi * dom)
        if self.annual:
            phase = (date.dt.dayofyear - 1) / 365.25
            x["year_sin"] = np.sin(2 * np.pi * phase)
            x["year_cos"] = np.cos(2 * np.pi * phase)
        for name, city in [("pickup", p), ("delivery", d)]:
            x[name + "_lat"] = city.map({k: v["lat"] for k, v in self.geography.items()})
            x[name + "_lon"] = city.map({k: v["lon"] for k, v in self.geography.items()})
            if (
                getattr(self, "raw_geo", False)
                and name + "_lat" in frame
                and name + "_lon" in frame
            ):
                rlat = pd.to_numeric(frame[name + "_lat"], errors="coerce")
                rlon = pd.to_numeric(frame[name + "_lon"], errors="coerce")
                valid = rlat.between(-90, 90) & rlon.between(-180, 180)
                # Prefer bounded, paired input coordinates; chart has no pair, so use fit lookup.
                x[name + "_lat"] = rlat.where(valid, x[name + "_lat"])
                x[name + "_lon"] = rlon.where(valid, x[name + "_lon"])
            x[name + "_geo_unknown"] = x[name + "_lat"].isna().astype(int)
        lat1 = np.radians(x.pickup_lat)
        lat2 = np.radians(x.delivery_lat)
        dlon = np.radians(x.delivery_lon - x.pickup_lon)
        a = (
            np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        ).clip(0, 1)
        x["geo_miles"] = 3958.76 * 2 * np.arcsin(np.sqrt(a))
        x["road_to_geo_ratio"] = (dist / x.geo_miles.where(x.geo_miles > 1)).clip(0.1, 20)
        if self.extended:
            # Diagnostic only. Excluded from final chart-compatible candidate selection.
            for k in ["market_index", "quote_signal"]:
                x[k] = pd.to_numeric(frame[k], errors="coerce") if k in frame else np.nan
        for c in CATS:
            x[c] = x[c].astype(str)
        return (
            x.drop(columns=["pickup", "delivery", "lane"])
            if getattr(self, "geo_only", False)
            else x
        )

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


CANDIDATES = {
    "median_rpm": {"kind": "global"},
    "equipment_median_rpm": {"kind": "equipment"},
    "ridge_logrpm": {"kind": "ridge", "annual": False},
    "ridge_logrpm_annual": {"kind": "ridge", "annual": True},
    "catboost_logrpm": {"kind": "cat", "annual": False, "target": "logrpm", "loss": "RMSE"},
    "catboost_logrpm_annual": {"kind": "cat", "annual": True, "target": "logrpm", "loss": "RMSE"},
    "catboost_rpm_mae": {"kind": "cat", "annual": False, "target": "rpm", "loss": "MAE"},
    "catboost_rpm_raw_geo": {"kind": "cat", "target": "rpm", "loss": "MAE", "raw_geo": True},
    "catboost_rpm_geo_only": {
        "kind": "cat",
        "target": "rpm",
        "loss": "MAE",
        "raw_geo": True,
        "geo_only": True,
    },
    "catboost_logrpm_extended": {
        "kind": "cat",
        "annual": False,
        "target": "logrpm",
        "loss": "RMSE",
        "extended": True,
    },
}


class RateRegressor:
    def __init__(self, name, threads=4):
        self.name = name
        self.threads = threads
        self.spec = CANDIDATES[name].copy()

    def fit(self, frame):
        _, distance = validate_core(frame)
        target = pd.to_numeric(frame.posted_rate, errors="coerce")
        if (~np.isfinite(target) | (target <= 0)).any():
            raise ValueError("Training target must be finite and positive")
        rpm = target / distance
        if self.spec["kind"] in ("global", "equipment"):
            self.global_rpm = float(rpm.median())
            self.equipment_rpm = rpm.groupby(_clean_city(frame.equipment)).median().to_dict()
            return self
        self.builder = FeatureBuilder(
            self.spec.get("annual", False),
            self.spec.get("extended", False),
            self.spec.get("raw_geo", False),
            self.spec.get("geo_only", False),
        )
        x = self.builder.fit_transform(frame)
        target = np.log(rpm) if self.spec.get("target", "logrpm") == "logrpm" else rpm
        if self.spec["kind"] == "ridge":
            nums = [c for c in x if c not in CATS]
            pre = ColumnTransformer(
                [
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CATS),
                    (
                        "num",
                        Pipeline(
                            [
                                (
                                    "impute",
                                    SimpleImputer(strategy="median", keep_empty_features=True),
                                ),
                                ("scale", StandardScaler()),
                            ]
                        ),
                        nums,
                    ),
                ],
                sparse_threshold=0.98,
            )
            self.model = Pipeline([("features", pre), ("ridge", Ridge(alpha=12.0))])
            self.model.fit(x, target)
        else:
            self.model = CatBoostRegressor(
                iterations=425,
                depth=6,
                learning_rate=0.055,
                l2_leaf_reg=6,
                loss_function=self.spec["loss"],
                cat_features=[c for c in CATS if c in x],
                random_seed=SEED,
                thread_count=self.threads,
                allow_writing_files=False,
                verbose=False,
                has_time=True,
                max_ctr_complexity=1,
            )
            self.model.fit(x, target)
        return self

    def predict(self, frame):
        _, distance = validate_core(frame)
        if self.spec["kind"] == "global":
            rate = np.full(len(frame), self.global_rpm)
        elif self.spec["kind"] == "equipment":
            rate = (
                _clean_city(frame.equipment)
                .map(self.equipment_rpm)
                .fillna(self.global_rpm)
                .to_numpy()
            )
        else:
            v = np.asarray(self.model.predict(self.builder.transform(frame)), float)
            rate = np.exp(v) if self.spec.get("target", "logrpm") == "logrpm" else v
        y = np.asarray(distance, float) * np.maximum(np.asarray(rate, float), 1e-6)
        if not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("Model produced invalid prediction")
        return y

    def explain(self):
        if self.spec["kind"] == "cat":
            return pd.DataFrame(
                {
                    "feature": self.model.feature_names_,
                    "importance": self.model.feature_importances_,
                }
            ).sort_values("importance", ascending=False)
        if self.spec["kind"] == "ridge":
            model = self.model
            names = model.named_steps["features"].get_feature_names_out()
            coef = np.asarray(model.named_steps["ridge"].coef_)
            return pd.DataFrame(
                {"feature": names, "coefficient": coef, "absolute_coefficient": np.abs(coef)}
            ).sort_values("absolute_coefficient", ascending=False)
        return pd.DataFrame({"feature": ["global_median_rpm"], "median_rpm": [self.global_rpm]})


def metrics(actual, pred):
    a = np.asarray(actual, float)
    b = np.asarray(pred, float)
    err = b - a
    return {
        "rows": len(a),
        "MAE": float(mean_absolute_error(a, b)),
        "RMSE": float(np.sqrt(mean_squared_error(a, b))),
        "MAPE_pct": float(np.mean(np.abs(err) / np.maximum(a, 1e-8)) * 100),
        "median_absolute_error": float(median_absolute_error(a, b)),
        "mean_signed_error": float(err.mean()),
        "R2": float(r2_score(a, b)) if len(a) > 1 else None,
    }


def matched_predictions(template, validation, pred):
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Template columns changed")
    if (
        template.load_id.isna().any()
        or template.load_id.duplicated().any()
        or validation.load_id.isna().any()
        or validation.load_id.duplicated().any()
    ):
        raise ValueError("IDs missing or duplicated")
    pred = pd.DataFrame(
        {"load_id": validation.load_id.astype(str), "predicted_rate": np.asarray(pred, float)}
    )
    if set(template.load_id.astype(str)) != set(pred.load_id):
        raise ValueError("Template IDs do not equal validation IDs")
    result = template[["load_id"]].merge(
        pred, on="load_id", how="left", validate="one_to_one", sort=False
    )
    if (
        result.predicted_rate.isna().any()
        or (~np.isfinite(result.predicted_rate)).any()
        or (result.predicted_rate <= 0).any()
    ):
        raise ValueError("Invalid final predictions")
    return result


class RoutedRateRegressor:
    """Use ordinary categorical estimator on familiar cities; coordinate-only on unseen cities."""

    def __init__(self, threads=4):
        self.name = "catboost_routed_geo"
        self.threads = threads

    def fit(self, frame):
        self.primary = RateRegressor("catboost_rpm_raw_geo", self.threads).fit(frame)
        self.cold = RateRegressor("catboost_rpm_geo_only", self.threads).fit(frame)
        self.seen_city = set(
            _clean_city(pd.concat([frame.pickup, frame.delivery], ignore_index=True))
        )
        return self

    def cold_mask(self, frame):
        return (
            ~_clean_city(frame.pickup).isin(self.seen_city)
            | ~_clean_city(frame.delivery).isin(self.seen_city)
        ).to_numpy()

    def predict(self, frame):
        out = self.primary.predict(frame)
        mask = self.cold_mask(frame)
        if mask.any():
            out[mask] = self.cold.predict(frame.loc[mask])
        return out

    def explain(self):
        return pd.concat(
            [
                self.primary.explain().assign(branch="familiar"),
                self.cold.explain().assign(branch="cold_city"),
            ],
            ignore_index=True,
        )
