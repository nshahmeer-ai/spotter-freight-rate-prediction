"""Execute end-to-end freight rate challenge. No external data/services used."""

from pathlib import Path
import argparse, json, sys, time, subprocess, platform, hashlib
import numpy as np, pandas as pd, joblib, catboost, sklearn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from freight_model import (
    CANDIDATES,
    RateRegressor,
    metrics,
    matched_predictions,
    validate_core,
    CORE,
)


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def data_audit(train, val, chart):
    dates = pd.to_datetime(train.date)
    vdates = pd.to_datetime(val.date)
    geo = pd.concat(
        [
            train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
            train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(
                ["city", "lat", "lon"], axis=1
            ),
        ]
    )
    new_p = ~val.pickup.isin(train.pickup)
    new_d = ~val.delivery.isin(train.delivery)
    lanes = set(zip(train.pickup, train.delivery))
    new_lane = ~pd.Series(list(zip(val.pickup, val.delivery))).isin(lanes)
    rpm = train.posted_rate / train.distance

    def facts(x):
        w = pd.to_numeric(x.weight, errors="coerce")
        return {
            "rows": len(x),
            "missing_by_column": x.isna().sum().to_dict(),
            "negative_weight": int((w < 0).sum()),
            "nonpositive_weight": int((w <= 0).sum()),
            "missing_weight": int(w.isna().sum()),
            "duplicate_ids": int(x.load_id.duplicated().sum()) if "load_id" in x else None,
            "duplicate_rows": int(x.duplicated().sum()),
            "date_min": str(x.date.min()),
            "date_max": str(x.date.max()),
            "pickup_cities": int(x.pickup.nunique()),
            "delivery_cities": int(x.delivery.nunique()),
        }

    return {
        "development": facts(train),
        "unlabelled_final": facts(val),
        "chart_rows": len(chart),
        "chart_columns": list(chart.columns),
        "target": {
            "min": float(train.posted_rate.min()),
            "median": float(train.posted_rate.median()),
            "max": float(train.posted_rate.max()),
            "zero_or_negative": int((train.posted_rate <= 0).sum()),
            "rpm_min": float(rpm.min()),
            "rpm_median": float(rpm.median()),
            "rpm_max": float(rpm.max()),
            "distance_rate_pearson": float(train.distance.corr(train.posted_rate)),
        },
        "unlabelled_novelty": {
            "unseen_pickup": int(new_p.sum()),
            "unseen_delivery": int(new_d.sum()),
            "unseen_either_city": int((new_p | new_d).sum()),
            "unseen_exact_lane": int(new_lane.sum()),
        },
        "location_lookup": {
            "training_cities": int(geo.city.nunique()),
            "max_unique_lat_per_city": int(geo.groupby("city").lat.nunique().max()),
            "max_unique_lon_per_city": int(geo.groupby("city").lon.nunique().max()),
            "fixed_chart_lane_training_rows": int(
                ((train.pickup == "Lexington") & (train.delivery == "Fort Wayne")).sum()
            ),
        },
        "development_equipment_rpm_median": rpm.groupby(train.equipment).median().to_dict(),
        "development_monthly_rpm_median": rpm.groupby(dates.dt.strftime("%Y-%m"))
        .median()
        .to_dict(),
        "notes": [
            "Target values preserved, no label-informed row removal.",
            "Weights missing or nonpositive treated as unavailable, impute training equipment median with global training fallback and explicit indicator.",
            "Raw coordinates in final validation unused; geography derived exclusively from training city lookup.",
            "market_index and quote_signal excluded from chart-compatible candidates because absent in official chart input; extended sensitivity diagnostic only.",
            "Load IDs used solely for mapping output.",
        ],
    }


def train_one(name, fit, test, threads):
    start = time.perf_counter()
    m = RateRegressor(name, threads).fit(fit)
    pred = m.predict(test)
    mtr = metrics(test.posted_rate, pred)
    mtr["fit_predict_seconds"] = round(time.perf_counter() - start, 3)
    return m, pred, mtr


def error_segments(fit, test, pred):
    x = test.copy()
    x["prediction"] = pred
    known = set(zip(fit.pickup, fit.delivery))
    x["lane_seen"] = (
        pd.Series(list(zip(x.pickup, x.delivery)), index=x.index)
        .isin(known)
        .map({True: "seen", False: "unseen"})
    )
    x["city_seen"] = (x.pickup.isin(fit.pickup) & x.delivery.isin(fit.delivery)).map(
        {True: "seen", False: "unseen"}
    )
    x["monthly"] = x.date.str[:7]
    x["distance_bin"] = pd.cut(
        x.distance,
        bins=[0, 250, 500, 1000, 2000, np.inf],
        labels=["0-250", "250-500", "500-1000", "1000-2000", "2000+"],
    )
    w = pd.to_numeric(x.weight, errors="coerce")
    x["weight_quality"] = np.where(w.isna() | w.le(0), "missing_or_nonpositive", "valid")
    out = []
    for field in [
        "equipment",
        "monthly",
        "distance_bin",
        "lane_seen",
        "city_seen",
        "weight_quality",
    ]:
        for label, z in x.groupby(field, observed=True):
            out.append(
                {
                    "segment_type": field,
                    "segment": str(label),
                    **metrics(z.posted_rate, z.prediction),
                }
            )
    return pd.DataFrame(out)


def plots(out, hold, pred):
    x = hold.copy()
    x["predicted_rate"] = pred
    x["residual"] = pred - x.posted_rate
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    ax.scatter(x.posted_rate, x.predicted_rate, s=6, alpha=0.2)
    mx = max(x.posted_rate.max(), x.predicted_rate.max())
    ax.plot([0, mx], [0, mx], ls="--", color="black")
    ax.set(
        xlabel="Observed freight rate ($)",
        ylabel="Predicted freight rate ($)",
        title="Sep–Oct temporal holdout: observed vs predicted",
    )
    fig.tight_layout()
    fig.savefig(out / "holdout_observed_vs_predicted.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(x.residual, bins=60, color="#064A56", alpha=0.85)
    ax.axvline(0, color="black", ls="--")
    ax.set(
        xlabel="Prediction minus observed rate ($)",
        ylabel="Loads",
        title="Holdout residual distribution",
    )
    fig.tight_layout()
    fig.savefig(out / "holdout_residual_distribution.png", dpi=160)
    plt.close(fig)


def chronological(frame, train_end, test_start, test_end):
    fit = frame[frame.date <= train_end]
    test = frame[(frame.date >= test_start) & (frame.date <= test_end)]
    if not len(fit) or not len(test) or fit.date.max() >= test.date.min():
        raise ValueError("Invalid chronological split")
    return fit, test


def main(args):
    start = time.perf_counter()
    data = Path(args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        k: data / n
        for k, n in {
            "train": "train_test.csv",
            "validation": "validation.csv",
            "template": "validation_predictions_template.csv",
            "chart": "december_chart_inputs.csv",
        }.items()
    }
    train = (
        pd.read_csv(paths["train"])
        .sort_values(["date", "load_id"], kind="stable")
        .reset_index(drop=True)
    )
    val = pd.read_csv(paths["validation"])
    template = pd.read_csv(paths["template"])
    chart = pd.read_csv(paths["chart"])
    for z in (train, val, chart):
        validate_core(z)
    if train.load_id.duplicated().any() or val.load_id.duplicated().any():
        raise ValueError("Duplicate IDs")
    audit = data_audit(train, val, chart)
    audit["sha256_original_data"] = {k: file_hash(v) for k, v in paths.items()}
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    # Model selection only on two earlier expanding-window folds; untouched Sep-Oct held out.
    folds = [
        ("jun", "2025-05-31", "2025-06-01", "2025-06-30"),
        ("jul_aug", "2025-06-30", "2025-07-01", "2025-08-31"),
    ]
    candidates = [n for n in CANDIDATES if not CANDIDATES[n].get("extended", False)]
    cv = []
    all_preds = []
    for fold, te, vs, ve in folds:
        fit, test = chronological(train, te, vs, ve)
        for name in candidates:
            _, pred, res = train_one(name, fit, test, args.threads)
            row = {
                "fold": fold,
                "model": name,
                "training_rows": len(fit),
                "train_start": fit.date.min(),
                "train_end": fit.date.max(),
                "evaluation_start": test.date.min(),
                "evaluation_end": test.date.max(),
                **res,
            }
            cv.append(row)
            all_preds.append(
                pd.DataFrame(
                    {
                        "fold": fold,
                        "model": name,
                        "load_id": test.load_id,
                        "date": test.date,
                        "posted_rate": test.posted_rate,
                        "predicted_rate": pred,
                    }
                )
            )
            print(
                f"{fold} {name}: MAE={res['MAE']:.2f} RMSE={res['RMSE']:.2f} ({res['fit_predict_seconds']:.1f}s)",
                flush=True,
            )
    cvdf = pd.DataFrame(cv)
    cvdf.to_csv(out / "model_selection_folds.csv", index=False)
    pd.concat(all_preds, ignore_index=True).to_csv(
        out / "development_cv_predictions.csv", index=False
    )
    agg = []
    for name, z in cvdf.groupby("model", sort=False):
        agg.append(
            {
                "model": name,
                "selection_rows": int(z.rows.sum()),
                "weighted_MAE": float(np.average(z.MAE, weights=z.rows)),
                "pooled_RMSE": float(np.sqrt(np.average(z.RMSE**2, weights=z.rows))),
                "weighted_MAPE_pct": float(np.average(z.MAPE_pct, weights=z.rows)),
            }
        )
    rank = pd.DataFrame(agg).sort_values("weighted_MAE", kind="stable").reset_index(drop=True)
    rank.to_csv(out / "model_selection_rank.csv", index=False)
    selected = str(rank.iloc[0].model)
    print("Selected from prior folds", selected, flush=True)
    fit, hold = chronological(train, "2025-08-31", "2025-09-01", "2025-10-31")
    locked, pred, hold_m = train_one(selected, fit, hold, args.threads)
    hpred = hold[
        ["load_id", "date", "equipment", "pickup", "delivery", "distance", "weight", "posted_rate"]
    ].copy()
    hpred["predicted_rate"] = pred
    hpred["residual"] = pred - hpred.posted_rate
    hpred.to_csv(out / "holdout_predictions.csv", index=False)
    error_segments(fit, hold, pred).to_csv(out / "holdout_segment_metrics.csv", index=False)
    plots(out, hold, pred)
    benchmarks = []
    for name in ["median_rpm", "equipment_median_rpm"]:
        _, bp, bm = train_one(name, fit, hold, args.threads)
        benchmarks.append({"model": name, **bm})
    # Full feature diagnostic cannot influence selection or production model; chart has no market/quote fields.
    ext = None
    if not args.skip_extended:
        _, ep, em = train_one("catboost_logrpm_extended", fit, hold, args.threads)
        ext = {
            "model": "catboost_logrpm_extended",
            **em,
            "not_selected_due_to_chart_feature_unavailability": True,
        }
    # Controlled cold-start stress: withhold six deterministic known city labels from Jan-Aug only,
    # then evaluate the locked model on Sep-Oct routes involving those withheld cities.
    cold = None
    if not args.skip_cold_start:
        city_counts = pd.concat([fit.pickup, fit.delivery]).value_counts().sort_index()
        withheld = sorted(city_counts.index)[:: max(1, len(city_counts) // 6)][:6]
        f0 = fit[~fit.pickup.isin(withheld) & ~fit.delivery.isin(withheld)]
        h0 = hold[hold.pickup.isin(withheld) | hold.delivery.isin(withheld)]
        _, cp, cm = train_one(selected, f0, h0, args.threads)
        cold = {
            "purpose": "Supplementary cold-start stress; no model selection from this result",
            "withheld_cities": withheld,
            "training_rows": len(f0),
            "metrics": cm,
        }
    # Final fit uses all labeled development data only after model family is locked.
    final = RateRegressor(selected, args.threads).fit(train)
    model_path = out / "final_model.joblib"
    joblib.dump(final, model_path, compress=3)
    final_metrics = {
        "model": selected,
        "development_training_rows": len(train),
        "training_start": train.date.min(),
        "training_end": train.date.max(),
        "selection_metric": "Pooled MAE in dollars across June and July-Aug expanding-window validation folds; no Sep-Oct tuning",
        "selected_cv": rank.iloc[0].to_dict(),
        "holdout": {
            "train_rows": len(fit),
            "test_start": hold.date.min(),
            "test_end": hold.date.max(),
            "metrics": hold_m,
            "comparison_baselines": benchmarks,
        },
        "extended_diagnostic": ext,
        "cold_start_stress": cold,
    }
    vpred = final.predict(val)
    dec_pred = final.predict(chart)
    submit = matched_predictions(template, val, vpred)
    submit.to_csv(out / "validation_predictions.csv", index=False, float_format="%.6f")
    dec = chart.copy()
    dec["predicted_rate"] = dec_pred
    dec.to_csv(out / "december_chart_inputs.csv", index=False, float_format="%.6f")
    final.explain().to_csv(out / "model_feature_importance.csv", index=False)
    # Independently reload checkpoint, guarantee identical predictions before handing it over.
    reload = joblib.load(model_path)
    vd = reload.predict(val)
    dd = reload.predict(chart)
    if not np.array_equal(vd, vpred) or not np.array_equal(dd, dec_pred):
        raise AssertionError("Serialized model failed exact prediction replay")
    final_metrics["verification"] = {
        "final_rows": len(submit),
        "unique_ids": int(submit.load_id.nunique()),
        "all_predictions_positive": bool((submit.predicted_rate > 0).all()),
        "final_min": float(vpred.min()),
        "final_max": float(vpred.max()),
        "final_mean": float(vpred.mean()),
        "chart_rows": len(dec),
        "chart_min": float(dec_pred.min()),
        "chart_max": float(dec_pred.max()),
        "chart_mean": float(dec_pred.mean()),
        "model_reload_exact": True,
        "validation_has_no_target": bool("posted_rate" not in val),
    }
    scorer = Path(__file__).resolve().with_name("score.py")
    cmd = [
        sys.executable,
        str(scorer),
        "--predictions",
        str(out / "validation_predictions.csv"),
        "--december-predictions",
        str(out / "december_chart_inputs.csv"),
        "--output-dir",
        str(out / "scorer_results"),
    ]
    sc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    (out / "scorer_log.txt").write_text(sc.stdout + sc.stderr)
    if sc.returncode:
        raise RuntimeError("Employer scorer failed: " + sc.stdout + sc.stderr)
    final_metrics["verification"]["employer_scorer_pass"] = True
    final_metrics["versions"] = {
        "python": platform.python_version(),
        "catboost": catboost.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }
    final_metrics["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    (out / "metrics.json").write_text(json.dumps(final_metrics, indent=2, allow_nan=False))
    print(json.dumps(final_metrics, indent=2), flush=True)
    print(sc.stdout.strip())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--skip-extended",
        action="store_true",
        help="Skip supplementary non-chart-feature sensitivity",
    )
    p.add_argument(
        "--skip-cold-start", action="store_true", help="Skip supplementary unseen-city stress test"
    )
    main(p.parse_args())
