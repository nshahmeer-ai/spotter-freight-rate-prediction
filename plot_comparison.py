"""Plot the pre-lock early validation comparison, not hidden final outcomes."""

import argparse
from pathlib import Path
import pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="outputs/model_selection_rank.csv")
    p.add_argument("--output", default="outputs/model_comparison.png")
    a = p.parse_args()
    x = pd.read_csv(a.input)
    x["model"] = x.model.map(
        {
            "catboost_rpm_mae": "V1 lookup / city cats",
            "catboost_rpm_raw_geo": "Raw coordinates / city cats",
            "catboost_rpm_geo_only": "V2 coordinate-only",
            "catboost_routed_geo": "Routed",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, scenario, title in zip(
        axes,
        ["temporal", "cold_city"],
        ["Early temporal folds (n=14,454)", "Early withheld-city stress (n=3,058)"],
    ):
        q = x[x.scenario.eq(scenario)]
        bars = ax.barh(q.model, q.MAE, color=["#a8b8c0", "#7f9fab", "#007f84", "#5c8a9a"])
        ax.bar_label(bars, fmt="$%.1f", padding=4, fontsize=10)
        ax.set_title(title)
        ax.set_xlabel("Mean absolute error ($), lower is better")
        ax.set_xlim(0, 320)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Model selection held before Sep–Oct diagnostic", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(Path(a.output), dpi=180)
    plt.close(fig)
