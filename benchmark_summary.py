"""Combine completed core/SVR benchmark results; no model refit or deployment."""

from pathlib import Path
import argparse, json
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAT = "catboost_rpm_geo_only"
LABELS = {
    "median_rpm": "Global median RPM",
    "equipment_median_rpm": "Equipment median RPM",
    CAT: "CatBoost (V2/V3)",
    "xgboost_rpm_mae": "XGBoost",
    "lightgbm_rpm_mae": "LightGBM",
    "random_forest_rpm": "Random Forest",
    "linear_svr_rpm": "Linear SVR",
    "rbf_svr_rpm_cap6000": "RBF SVR (6k cap)",
    "rbf_svr_rpm_full": "RBF SVR (full)",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs", default="outputs")
    a = p.parse_args()
    o = Path(a.outputs)
    parts = [
        pd.read_csv(o / "benchmark_pooled_metrics.csv"),
        pd.read_csv(o / "benchmark_svr_pooled_metrics.csv"),
    ]
    if (o / "benchmark_svr_full_pooled_metrics.csv").exists():
        parts.append(pd.read_csv(o / "benchmark_svr_full_pooled_metrics.csv"))
    full_exact = len(parts) == 3
    full_early = False
    if not full_exact and (o / "benchmark_svr_full_completed_folds.csv").exists():
        partial = pd.read_csv(o / "benchmark_svr_full_completed_folds.csv")
        approx = []
        for scenario, z in partial.groupby("scenario"):
            if scenario.startswith("early") and len(z) == 2:
                approx.append(
                    {
                        "scenario": scenario,
                        "model": "rbf_svr_rpm_full",
                        "rows": int(z.test_rows.sum()),
                        "MAE": float(np.average(z.MAE, weights=z.test_rows)),
                        "RMSE": float(np.sqrt(np.average(z.RMSE**2, weights=z.test_rows))),
                        "MAPE_pct": float(np.average(z.MAPE_pct, weights=z.test_rows)),
                        "fit_predict_seconds": float(z.fit_predict_seconds.sum()),
                        "precision": "approximate: rounded fold logs",
                    }
                )
        full_early = len(approx) == 2
        if full_early:
            parts.append(pd.DataFrame(approx))
    x = pd.concat(parts, ignore_index=True)
    if "precision" not in x:
        x["precision"] = "exact aggregate"
    else:
        x["precision"] = x.precision.fillna("exact aggregate")
    x.to_csv(o / "benchmark_all_models_pooled.csv", index=False)
    q = x[x.scenario.str.startswith("early")].pivot(index="model", columns="scenario", values="MAE")
    rows = []
    for name, row in q.iterrows():
        t = float(row.early_temporal / q.loc[CAT, "early_temporal"])
        c = float(row.early_cold_city / q.loc[CAT, "early_cold_city"])
        rows.append(
            {
                "model": name,
                "temporal_ratio_to_catboost": t,
                "cold_ratio_to_catboost": c,
                "composite": (t + c) / 2,
                "qualifies": bool(
                    name != CAT
                    and name != "rbf_svr_rpm_cap6000"
                    and t <= 1.02
                    and c <= 0.95
                    and (t + c) / 2 <= 0.95
                ),
                "equal_fit_rows": name != "rbf_svr_rpm_cap6000",
            }
        )
    rank = pd.DataFrame(rows).sort_values("composite")
    rank.to_csv(o / "benchmark_all_models_rank.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    maxval = x[x.scenario.str.startswith("early")].MAE.max()
    for ax, scenario, title in zip(
        axes,
        ["early_temporal", "early_cold_city"],
        ["Temporal (14,454 rows)", "Withheld city (3,058 rows)"],
    ):
        z = x[x.scenario.eq(scenario)]
        b = ax.barh(
            [LABELS[m] for m in z.model],
            z.MAE,
            color=["#007f84" if m == CAT else "#90aeb8" for m in z.model],
        )
        ax.bar_label(b, fmt="$%.1f", padding=3)
        ax.set_xlim(0, maxval * 1.22)
        ax.set_title(title)
        ax.set_xlabel("MAE ($), lower is better")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Fixed CPU benchmark on identical early evaluation windows", fontsize=15, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(o / "benchmark_all_models.png", dpi=180)
    plt.close(fig)
    result = {
        "best_composite": str(rank.iloc[0].model),
        "qualifying_alternatives": rank[rank.qualifies].model.tolist(),
        "full_rbf_completed": full_exact,
        "full_rbf_early_complete": full_exact or full_early,
        "full_rbf_early_precision": (
            "exact"
            if full_exact
            else ("approximate from rounded fold logs" if full_early else "unavailable")
        ),
        "official_model_unchanged": CAT,
        "capped_rbf_not_equal_fit_rows": True,
        "selection_protocol": "Fixed MAE gate (temporal ratio <=1.02, cold <=.95, composite <=.95); no later evaluation used for ranking; capped RBF not considered eligible because fewer fit rows.",
        "hidden_final_labels_available": False,
    }
    (o / "benchmark_all_models_summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(x.to_string(index=False))


if __name__ == "__main__":
    main()
