"""Train and select freight-rate models on chronological and cold-city folds."""

from pathlib import Path
import argparse, json, sys, time, subprocess, platform, shutil
import numpy as np, pandas as pd, joblib, catboost, sklearn, matplotlib
from freight_model import (
    RateRegressor,
    RoutedRateRegressor,
    metrics,
    matched_predictions,
    validate_core,
)
from v1_reference import data_audit, file_hash, chronological, error_segments, plots

V1 = "catboost_rpm_mae"
RAW = "catboost_rpm_raw_geo"
GEO = "catboost_rpm_geo_only"
ROUTED = "catboost_routed_geo"
CANDIDATES = [V1, RAW, GEO, ROUTED]
FOLDS = [
    ("jun", "2025-05-31", "2025-06-01", "2025-06-30"),
    ("jul_aug", "2025-06-30", "2025-07-01", "2025-08-31"),
]


# Fixed prior to evaluating data: temporal increase <=2%, cold MAE reduction >=5%;
# among qualifying models minimize equally weighted temporal and cold normalized MAE.
def create(name, threads):
    return RoutedRateRegressor(threads) if name == ROUTED else RateRegressor(name, threads)


def fit_all(fit, test, threads):
    start = time.perf_counter()
    models = {n: create(n, threads).fit(fit) for n in [V1, RAW, GEO]}
    route = RoutedRateRegressor(threads)
    route.primary = models[RAW]
    route.cold = models[GEO]
    route.seen_city = set(pd.concat([fit.pickup, fit.delivery]).dropna().astype(str).str.strip())
    models[ROUTED] = route
    pred = {n: m.predict(test) for n, m in models.items()}
    return models, pred, round(time.perf_counter() - start, 3)


def withheld_cities(fit, offset):
    cities = sorted(set(fit.pickup) | set(fit.delivery))
    step = max(1, len(cities) // 6)
    return cities[offset::step][:6]


def aggregate(rows):
    out = []
    for (typ, name), z in pd.DataFrame(rows).groupby(["scenario", "model"], sort=False):
        out.append(
            {
                "scenario": typ,
                "model": name,
                "rows": int(z.rows.sum()),
                "MAE": float(np.average(z.MAE, weights=z.rows)),
                "RMSE": float(np.sqrt(np.average(z.RMSE**2, weights=z.rows))),
                "MAPE_pct": float(np.average(z.MAPE_pct, weights=z.rows)),
            }
        )
    return pd.DataFrame(out)


def main(a):
    start = time.perf_counter()
    data = Path(a.data_dir)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = {
        k: data / n
        for k, n in {
            "train": "train_test.csv",
            "validation": "validation.csv",
            "template": "validation_predictions_template.csv",
            "chart": "december_chart_inputs.csv",
        }.items()
    }
    tr = (
        pd.read_csv(p["train"])
        .sort_values(["date", "load_id"], kind="stable")
        .reset_index(drop=True)
    )
    va = pd.read_csv(p["validation"])
    te = pd.read_csv(p["template"])
    ch = pd.read_csv(p["chart"])
    for z in (tr, va, ch):
        validate_core(z)
    audit = data_audit(tr, va, ch)
    audit["sha256_original_data"] = {k: file_hash(v) for k, v in p.items()}
    audit["notes"] = [n for n in audit["notes"] if not n.startswith("Raw coordinates")]
    audit["notes"].append(
        "V2 uses physically bounded paired raw coordinates if available; chart falls back to train-only city lookup; v1 comparator ignores raw inputs."
    )
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2))
    rows = []
    pred_rows = []
    withheld = []
    for fold, te_, vs, ve in FOLDS:
        fit, test = chronological(tr, te_, vs, ve)
        for scenario in ("temporal", "cold_city"):
            if scenario == "cold_city":
                cities = withheld_cities(fit, 0 if fold == "jun" else 2)
                f = fit[~fit.pickup.isin(cities) & ~fit.delivery.isin(cities)]
                t = test[test.pickup.isin(cities) | test.delivery.isin(cities)]
                withheld.append(
                    {"fold": fold, "cities": cities, "fit_rows": len(f), "test_rows": len(t)}
                )
            else:
                f, t = fit, test
            _, pred, sec = fit_all(f, t, a.threads)
            for name, y in pred.items():
                m = metrics(t.posted_rate, y)
                rows.append(
                    {
                        "fold": fold,
                        "scenario": scenario,
                        "model": name,
                        "training_rows": len(f),
                        "fit_predict_group_seconds": sec,
                        **m,
                    }
                )
                pred_rows.append(
                    pd.DataFrame(
                        {
                            "fold": fold,
                            "scenario": scenario,
                            "model": name,
                            "load_id": t.load_id,
                            "date": t.date,
                            "posted_rate": t.posted_rate,
                            "predicted_rate": y,
                        }
                    )
                )
                print(
                    f"{fold} {scenario} {name}: MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f}", flush=True
                )
    cv = pd.DataFrame(rows)
    cv.to_csv(out / "model_selection_folds.csv", index=False)
    pd.concat(pred_rows).to_csv(out / "development_cv_predictions.csv", index=False)
    agg = aggregate(rows)
    agg.to_csv(out / "model_selection_rank.csv", index=False)
    pivot = agg.pivot(index="model", columns="scenario", values="MAE")
    gates = []
    for n in CANDIDATES:
        temporal = float(pivot.loc[n, "temporal"] / pivot.loc[V1, "temporal"])
        cold = float(pivot.loc[n, "cold_city"] / pivot.loc[V1, "cold_city"])
        gates.append(
            {
                "model": n,
                "temporal_mae_ratio": temporal,
                "cold_mae_ratio": cold,
                "composite": (temporal + cold) / 2,
                "qualifies": bool(n != V1 and temporal <= 1.02 and cold <= 0.95),
            }
        )
    qualifying = [g for g in gates if g["qualifies"]]
    selected = min(qualifying, key=lambda g: g["composite"])["model"] if qualifying else V1
    pd.DataFrame(gates).to_csv(out / "selection_gate.csv", index=False)
    print("LOCKED", selected, "before later holdout evaluation", flush=True)
    (out / "selection_lock.json").write_text(
        json.dumps(
            {
                "selected": selected,
                "gates": gates,
                "withheld_cities": withheld,
                "gate_protocol": "Temporal <=1.02 times v1 MAE, cold <=0.95 times v1 MAE; minimize mean of normalized temporal and cold MAE among qualifying candidates; fallback v1.",
            },
            indent=2,
        )
    )
    fit, hold = chronological(tr, "2025-08-31", "2025-09-01", "2025-10-31")
    mods, pred, secs = fit_all(fit, hold, a.threads)
    yp = pred[selected]
    later = {n: metrics(hold.posted_rate, y) for n, y in pred.items()}
    for n in ("median_rpm", "equipment_median_rpm"):
        later[n] = metrics(hold.posted_rate, create(n, a.threads).fit(fit).predict(hold))
    h = hold[
        ["load_id", "date", "equipment", "pickup", "delivery", "distance", "weight", "posted_rate"]
    ].copy()
    h["predicted_rate"] = yp
    h["residual"] = yp - h.posted_rate
    h.to_csv(out / "holdout_predictions.csv", index=False)
    error_segments(fit, hold, yp).to_csv(out / "holdout_segment_metrics.csv", index=False)
    plots(out, hold, yp)
    # Same six-city Sep/Oct stress used in v1, reused only as post-lock diagnostic.
    cities = withheld_cities(fit, 0)
    f = fit[~fit.pickup.isin(cities) & ~fit.delivery.isin(cities)]
    t = hold[hold.pickup.isin(cities) | hold.delivery.isin(cities)]
    _, pp, _ = fit_all(f, t, a.threads)
    cold_later = {n: metrics(t.posted_rate, y) for n, y in pp.items()}
    final = create(selected, a.threads).fit(tr)
    joblib.dump(final, out / "final_model.joblib", compress=3)
    vp = final.predict(va)
    cp = final.predict(ch)
    submit = matched_predictions(te, va, vp)
    submit.to_csv(out / "validation_predictions.csv", index=False, float_format="%.6f")
    dec = ch.copy()
    dec["predicted_rate"] = cp
    dec.to_csv(out / "december_chart_inputs.csv", index=False, float_format="%.6f")
    final.explain().to_csv(out / "model_feature_importance.csv", index=False)
    re = joblib.load(out / "final_model.joblib")
    assert np.array_equal(vp, re.predict(va)) and np.array_equal(cp, re.predict(ch))
    scorer = Path(__file__).resolve().with_name("score.py")
    sc = subprocess.run(
        [
            sys.executable,
            str(scorer),
            "--predictions",
            str(out / "validation_predictions.csv"),
            "--december-predictions",
            str(out / "december_chart_inputs.csv"),
            "--output-dir",
            str(out / "scorer_results"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    (out / "scorer_log.txt").write_text(sc.stdout + sc.stderr)
    known = set(tr.pickup) | set(tr.delivery)
    novel = ~va.pickup.isin(known) | ~va.delivery.isin(known)
    v1fit = create(V1, a.threads).fit(tr)
    v1p = v1fit.predict(va)
    v1c = v1fit.predict(ch)
    changes = pd.DataFrame(
        {
            "load_id": va.load_id,
            "unseen_city": novel,
            "v1_prediction": v1p,
            "selected_prediction": vp,
            "difference": vp - v1p,
        }
    )
    changes.to_csv(out / "final_prediction_comparison.csv", index=False)

    def summary(mask):
        q = changes[mask]
        return {
            "rows": len(q),
            "v1_mean": float(q.v1_prediction.mean()),
            "selected_mean": float(q.selected_prediction.mean()),
            "mean_abs_difference": float(q.difference.abs().mean()),
        }

    result = {
        "model": selected,
        "development_training_rows": len(tr),
        "training_start": tr.date.min(),
        "training_end": tr.date.max(),
        "selection_protocol": json.load(open(out / "selection_lock.json")),
        "early_cv": agg.to_dict("records"),
        "holdout": {
            "train_rows": len(fit),
            "test_rows": len(hold),
            "test_start": hold.date.min(),
            "test_end": hold.date.max(),
            "metrics": later[selected],
            "all_models": later,
            "prior_v1_access": True,
        },
        "cold_start_stress": {
            "withheld_cities": cities,
            "training_rows": len(f),
            "test_rows": len(t),
            "metrics": cold_later[selected],
            "all_models": cold_later,
            "post_lock_only": True,
        },
        "final_comparison": {
            "seen": summary(~novel),
            "unseen": summary(novel),
            "no_labels": True,
            "v1_chart_mean": float(v1c.mean()),
        },
        "verification": {
            "final_rows": len(submit),
            "unique_ids": int(submit.load_id.nunique()),
            "all_predictions_positive": bool((vp > 0).all()),
            "final_min": float(vp.min()),
            "final_max": float(vp.max()),
            "final_mean": float(vp.mean()),
            "chart_rows": len(ch),
            "chart_min": float(cp.min()),
            "chart_max": float(cp.max()),
            "chart_mean": float(cp.mean()),
            "model_reload_exact": True,
            "employer_scorer_pass": True,
            "validation_has_no_target": bool("posted_rate" not in va),
        },
        "versions": {
            "python": platform.python_version(),
            "catboost": catboost.__version__,
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
    print(sc.stdout)
    if out.resolve() == Path("outputs").resolve():
        shutil.copyfile(out / "validation_predictions.csv", "validation_predictions.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--threads", type=int, default=4)
    main(p.parse_args())
