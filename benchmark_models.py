"""Fixed candidate benchmark for V2 geo-compatible model; no change to official predictions."""

from pathlib import Path
import argparse, json, time, platform
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import catboost, sklearn, xgboost, lightgbm
from sklearn.ensemble import RandomForestRegressor
from freight_model import FeatureBuilder, RateRegressor, metrics
from run_assessment import FOLDS, withheld_cities
from v1_reference import chronological

NAMES = [
    "median_rpm",
    "equipment_median_rpm",
    "catboost_rpm_geo_only",
    "xgboost_rpm_mae",
    "lightgbm_rpm_mae",
    "random_forest_rpm",
]
CAT = "catboost_rpm_geo_only"
SEED = 2025


def make(name, threads):
    if name == "xgboost_rpm_mae":
        return xgboost.XGBRegressor(
            objective="reg:absoluteerror",
            n_estimators=425,
            max_depth=6,
            learning_rate=0.055,
            reg_lambda=6,
            tree_method="hist",
            n_jobs=threads,
            random_state=SEED,
        )
    if name == "lightgbm_rpm_mae":
        return lightgbm.LGBMRegressor(
            objective="regression_l1",
            n_estimators=425,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.055,
            reg_lambda=6,
            min_child_samples=20,
            n_jobs=threads,
            random_state=SEED,
            verbose=-1,
            deterministic=True,
            force_col_wise=True,
        )
    if name == "random_forest_rpm":
        return RandomForestRegressor(
            n_estimators=180,
            max_depth=16,
            min_samples_leaf=10,
            criterion="squared_error",
            n_jobs=threads,
            random_state=SEED,
            max_features=1.0,
        )
    raise ValueError(name)


def build_numeric(fit, test):
    b = FeatureBuilder(raw_geo=True, geo_only=True).fit(fit)
    a = b.transform(fit)
    z = b.transform(test)
    # No label info; categorical levels learned on training only. Unseen categories all zero.
    cats = sorted(a.equipment.unique())

    def encode(x):
        n = x.drop(columns=["equipment"]).astype(float)
        for c in cats:
            n["equipment=" + c] = (x.equipment == c).astype(float)
        return n

    a, z = encode(a), encode(z)
    fill = a.median().fillna(0)
    return a.fillna(fill), z.fillna(fill)


def evaluate(name, fit, test, threads):
    start = time.perf_counter()
    if name in ["median_rpm", "equipment_median_rpm", CAT]:
        m = RateRegressor(name, threads).fit(fit)
        prediction = m.predict(test)
    else:
        a, b = build_numeric(fit, test)
        target = fit.posted_rate / fit.distance
        m = make(name, threads)
        m.fit(a, target)
        prediction = np.maximum(np.asarray(m.predict(b), float), 1e-6) * test.distance.to_numpy()
    elapsed = time.perf_counter() - start
    return prediction, {
        **metrics(test.posted_rate, prediction),
        "fit_predict_seconds": round(elapsed, 3),
    }


def aggregate(rows):
    result = []
    for (scenario, name), z in pd.DataFrame(rows).groupby(["scenario", "model"], sort=False):
        result.append(
            {
                "scenario": scenario,
                "model": name,
                "rows": int(z.rows.sum()),
                "MAE": float(np.average(z.MAE, weights=z.rows)),
                "RMSE": float(np.sqrt(np.average(z.RMSE**2, weights=z.rows))),
                "MAPE_pct": float(np.average(z.MAPE_pct, weights=z.rows)),
                "fit_predict_seconds": float(z.fit_predict_seconds.sum()),
            }
        )
    return pd.DataFrame(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--skip-later", action="store_true")
    a = p.parse_args()
    st = time.perf_counter()
    out = Path(a.outputs)
    out.mkdir(parents=True, exist_ok=True)
    train = (
        pd.read_csv(Path(a.data_dir) / "train_test.csv")
        .sort_values(["date", "load_id"], kind="stable")
        .reset_index(drop=True)
    )
    rows = []
    preds = []
    splits = []

    def record(fold, scenario, fit, test, cities=None):
        splits.append(
            {
                "fold": fold,
                "scenario": scenario,
                "fit_rows": len(fit),
                "test_rows": len(test),
                "withheld_cities": cities or [],
                "fit_end": fit.date.max(),
                "test_start": test.date.min(),
                "test_end": test.date.max(),
            }
        )
        for name in NAMES:
            y, m = evaluate(name, fit, test, a.threads)
            rows.append(
                {"fold": fold, "scenario": scenario, "model": name, "training_rows": len(fit), **m}
            )
            preds.append(
                pd.DataFrame(
                    {
                        "fold": fold,
                        "scenario": scenario,
                        "model": name,
                        "load_id": test.load_id,
                        "date": test.date,
                        "posted_rate": test.posted_rate,
                        "predicted_rate": y,
                    }
                )
            )
            print(
                f"{fold} {scenario} {name}: MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} MAPE={m['MAPE_pct']:.2f}% time={m['fit_predict_seconds']:.2f}s",
                flush=True,
            )

    for fold, te, vs, ve in FOLDS:
        fit, test = chronological(train, te, vs, ve)
        record(fold, "early_temporal", fit, test)
        cities = withheld_cities(fit, 0 if fold == "jun" else 2)
        f = fit[~fit.pickup.isin(cities) & ~fit.delivery.isin(cities)]
        t = test[test.pickup.isin(cities) | test.delivery.isin(cities)]
        record(fold, "early_cold_city", f, t, cities)
    agg = aggregate(rows)
    agg.to_csv(out / "benchmark_early_pooled.csv", index=False)
    q = agg.pivot(index="model", columns="scenario", values="MAE")
    gates = []
    for n in NAMES:
        t = float(q.loc[n, "early_temporal"] / q.loc[CAT, "early_temporal"])
        c = float(q.loc[n, "early_cold_city"] / q.loc[CAT, "early_cold_city"])
        gates.append(
            {
                "model": n,
                "temporal_ratio_to_catboost": t,
                "cold_ratio_to_catboost": c,
                "equal_weight_composite": (t + c) / 2,
                "material_upgrade_gate": bool(
                    n != CAT and t <= 1.02 and c <= 0.95 and (t + c) / 2 <= 0.95
                ),
            }
        )
    gate = pd.DataFrame(gates).sort_values("equal_weight_composite")
    gate.to_csv(out / "benchmark_selection_gate.csv", index=False)
    lock = {
        "protocol": "Before later diagnostic: alternate must have early temporal MAE <=102% of CatBoost, early cold MAE <=95% and equal-weight normalized composite <=95%; rank by composite. No automatic deployment change.",
        "best_composite": str(gate.iloc[0].model),
        "materially_qualifying": gate[gate.material_upgrade_gate].model.tolist(),
        "official_model_unchanged": CAT,
    }
    (out / "benchmark_selection_lock.json").write_text(json.dumps(lock, indent=2))
    print("LOCKED", lock, flush=True)
    if not a.skip_later:
        fit, test = chronological(train, "2025-08-31", "2025-09-01", "2025-10-31")
        record("sep_oct", "later_temporal", fit, test)
        cities = withheld_cities(fit, 0)
        f = fit[~fit.pickup.isin(cities) & ~fit.delivery.isin(cities)]
        t = test[test.pickup.isin(cities) | test.delivery.isin(cities)]
        record("sep_oct", "later_cold_city", f, t, cities)
    pd.DataFrame(rows).to_csv(out / "benchmark_fold_metrics.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(out / "benchmark_predictions.csv", index=False)
    allagg = aggregate(rows)
    allagg.to_csv(out / "benchmark_pooled_metrics.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    labels = {
        "median_rpm": "Global median RPM",
        "equipment_median_rpm": "Equipment median RPM",
        CAT: "CatBoost (V2/V3)",
        "xgboost_rpm_mae": "XGBoost",
        "lightgbm_rpm_mae": "LightGBM",
        "random_forest_rpm": "Random Forest",
    }
    maxval = agg.MAE.max()
    for ax, scenario, title in zip(
        axes,
        ["early_temporal", "early_cold_city"],
        ["Early temporal (n=14,454)", "Early withheld-city (n=3,058)"],
    ):
        q = agg[agg.scenario.eq(scenario)]
        b = ax.barh(
            [labels[m] for m in q.model],
            q.MAE,
            color=["#007f84" if m == CAT else "#90aeb8" for m in q.model],
        )
        ax.bar_label(b, fmt="$%.1f", padding=3)
        ax.set_xlim(0, maxval * 1.22)
        ax.set_title(title)
        ax.set_xlabel("MAE ($), lower is better")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Fixed ML benchmark on matching early folds", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "benchmark_models.png", dpi=180)
    plt.close(fig)
    details = {
        "selection_lock": lock,
        "splits": splits,
        "threads": a.threads,
        "seed": SEED,
        "elapsed_seconds": round(time.perf_counter() - st, 3),
        "versions": {
            "python": platform.python_version(),
            "catboost": catboost.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "sklearn": sklearn.__version__,
        },
        "model_parameters": {
            "CatBoost": "425 trees, depth 6, LR .055, L2 6, MAE; native equipment category (unchanged official model)",
            "XGBoost": "425 trees, depth 6, LR .055, L2 6, absolute error, hist",
            "LightGBM": "425 trees, depth 6, 31 leaves, LR .055, L2 6, regression L1",
            "RandomForest": "180 trees, depth 16, min leaf 10, squared error; one-hot equipment",
        },
        "features": "Same geo-only feature information, one-hot equipment and train median imputation for XGB/LGBM/RF; native equipment/missing handling for CatBoost. Targets RPM; convert predicted RPM × road miles into USD.",
        "later_diagnostic_prior_access": True,
        "official_validation_labels_available": False,
    }
    (out / "benchmark_protocol.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
