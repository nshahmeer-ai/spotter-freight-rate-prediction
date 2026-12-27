"""SVM regression supplements; fixed hyperparameters, matching evaluation windows."""

from pathlib import Path
import argparse, time, json
import numpy as np, pandas as pd
from sklearn.svm import LinearSVR, SVR
from sklearn.preprocessing import StandardScaler
from benchmark_models import (
    build_numeric,
    aggregate,
    FOLDS,
    withheld_cities,
    chronological,
    metrics,
    SEED,
)

NAMES = ["linear_svr_rpm", "rbf_svr_rpm_cap6000"]


def evaluate(name, fit, test):
    st = time.perf_counter()
    # RBF complexity scales poorly; deterministic time-spanning subset, not target-selected.
    if name == "rbf_svr_rpm_cap6000":
        fit = fit.iloc[np.linspace(0, len(fit) - 1, min(6000, len(fit)), dtype=int)]
        model = SVR(kernel="rbf", C=5.0, epsilon=0.1, gamma="scale", cache_size=256)
    else:
        model = LinearSVR(
            C=0.1,
            epsilon=0.1,
            loss="epsilon_insensitive",
            dual="auto",
            tol=1e-4,
            max_iter=20000,
            random_state=SEED,
        )
    x, z = build_numeric(fit, test)
    sc = StandardScaler().fit(x)
    model.fit(sc.transform(x), fit.posted_rate / fit.distance)
    pred = np.maximum(model.predict(sc.transform(z)), 1e-6) * test.distance.to_numpy()
    return pred, {
        "training_rows": len(fit),
        **metrics(test.posted_rate, pred),
        "fit_predict_seconds": round(time.perf_counter() - st, 3),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--outputs", default="outputs")
    a = p.parse_args()
    out = Path(a.outputs)
    train = (
        pd.read_csv(Path(a.data_dir) / "train_test.csv")
        .sort_values(["date", "load_id"], kind="stable")
        .reset_index(drop=True)
    )
    rows = []
    preds = []

    def record(fold, scenario, f, t):
        for name in NAMES:
            y, m = evaluate(name, f, t)
            rows.append({"fold": fold, "scenario": scenario, "model": name, **m})
            preds.append(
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
                f"{fold} {scenario} {name}: fit={m['training_rows']} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} MAPE={m['MAPE_pct']:.2f}% time={m['fit_predict_seconds']:.2f}s",
                flush=True,
            )

    for fold, te, vs, ve in FOLDS:
        f, t = chronological(train, te, vs, ve)
        record(fold, "early_temporal", f, t)
        cities = withheld_cities(f, 0 if fold == "jun" else 2)
        record(
            fold,
            "early_cold_city",
            f[~f.pickup.isin(cities) & ~f.delivery.isin(cities)],
            t[t.pickup.isin(cities) | t.delivery.isin(cities)],
        )
    f, t = chronological(train, "2025-08-31", "2025-09-01", "2025-10-31")
    record("sep_oct", "later_temporal", f, t)
    cities = withheld_cities(f, 0)
    record(
        "sep_oct",
        "later_cold_city",
        f[~f.pickup.isin(cities) & ~f.delivery.isin(cities)],
        t[t.pickup.isin(cities) | t.delivery.isin(cities)],
    )
    pd.DataFrame(rows).to_csv(out / "benchmark_svr_fold_metrics.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(out / "benchmark_svr_predictions.csv", index=False)
    aggregate(rows).to_csv(out / "benchmark_svr_pooled_metrics.csv", index=False)
    (out / "benchmark_svr_protocol.json").write_text(
        json.dumps(
            {
                "linear": "LinearSVR C=.1 epsilon=.1 loss epsilon-insensitive dual auto max_iter 20000; full matching fit rows",
                "rbf": "RBF SVR C=5 epsilon=.1 gamma=scale; capped 6,000 evenly time-spanning fit rows, unequal training size; training imputation and scaling on subset",
                "seed": SEED,
                "target": "RPM × miles, same feature information as core benchmark",
                "later_diagnostic_prior_access": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
