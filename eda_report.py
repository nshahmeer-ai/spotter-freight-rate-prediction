"""Reproduce the two-panel EDA figure included in the candidate review report."""

from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    src = Path("data/train_test.csv")
    out = Path("outputs/eda_summary.png")
    x = pd.read_csv(src)
    x["date"] = pd.to_datetime(x.date)
    x["month"] = x.date.dt.month
    x["rpm"] = x.posted_rate / x.distance
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), dpi=180)
    ax = axs[0]
    sample = x.sample(6500, random_state=42)
    ax.scatter(sample.distance, sample.posted_rate, s=5, alpha=0.25, color="#067c83")
    ax.set(
        xlabel="Distance (miles)",
        ylabel="Posted rate (USD)",
        title="Distance is a strong predictor",
    )
    ax.grid(alpha=0.2)
    ax = axs[1]
    months = x.groupby("month").rpm.median()
    ax.plot(months.index, months.values, marker="o", color="#14314c")
    ax.set_xticks(months.index)
    ax.set_xticklabels(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"], rotation=45
    )
    ax.set(ylabel="Median USD/mile", title="Monthly rate-per-mile trend")
    ax.grid(alpha=0.2)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Labeled development data (48,000 records)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Created {out}")


if __name__ == "__main__":
    main()
