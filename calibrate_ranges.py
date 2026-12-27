"""Empirical 90% residual ranges from early OOF only; later diagnostics never tune widths."""

from pathlib import Path
import argparse, json, math
import numpy as np, pandas as pd
from freight_model import RateRegressor
from v1_reference import chronological


def radius(residuals, coverage=0.90):
    r = np.sort(np.abs(np.asarray(residuals, float)))
    # Finite-sample conservative order statistic, not a guarantee for time-shifted data.
    k = min(len(r), math.ceil((len(r) + 1) * coverage))
    return float(r[k - 1])


def evaluate(actual, pred, q):
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    lo = np.maximum(0, p - q)
    hi = p + q
    return {
        "rows": len(a),
        "empirical_coverage": float(np.mean((a >= lo) & (a <= hi))),
        "mean_width_usd": float(np.mean(hi - lo)),
        "median_width_usd": float(np.median(hi - lo)),
        "radius_usd": q,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    out = Path(a.outputs)
    x = pd.read_csv(out / "development_cv_predictions.csv")
    x = x[x.model.eq("catboost_rpm_geo_only")]
    groups = {}
    for label, sc in [("familiar", "temporal"), ("cold_city", "cold_city")]:
        g = x[x.scenario.eq(sc)]
        groups[label] = {
            "calibration_rows": len(g),
            "radius_usd": radius(g.posted_rate - g.predicted_rate),
        }
    h = pd.read_csv(out / "holdout_predictions.csv")
    later = {
        "familiar": evaluate(h.posted_rate, h.predicted_rate, groups["familiar"]["radius_usd"])
    }
    train = (
        pd.read_csv(Path(a.data_dir) / "train_test.csv")
        .sort_values(["date", "load_id"], kind="stable")
        .reset_index(drop=True)
    )
    fit, hold = chronological(train, "2025-08-31", "2025-09-01", "2025-10-31")
    cities = json.load(open(out / "metrics.json"))["cold_start_stress"]["withheld_cities"]
    f = fit[~fit.pickup.isin(cities) & ~fit.delivery.isin(cities)]
    t = hold[hold.pickup.isin(cities) | hold.delivery.isin(cities)]
    pred = RateRegressor("catboost_rpm_geo_only", a.threads).fit(f).predict(t)
    later["cold_city"] = evaluate(t.posted_rate, pred, groups["cold_city"]["radius_usd"])
    r = {
        "nominal_empirical_coverage": 0.90,
        "method": "Absolute dollar residual conservative 90% order statistic on early held-out predictions; separate temporal and withheld-city pools; non-exchangeable chronological data means no coverage guarantee.",
        "early_groups": groups,
        "later_diagnostic": later,
        "final_validation_labels_available": False,
        "calibration_source": "outputs/development_cv_predictions.csv; geo-only V2 predictions only",
    }
    (out / "empirical_ranges.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
