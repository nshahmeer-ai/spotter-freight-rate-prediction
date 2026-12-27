"""Preserve measured completed full-RBF fold metrics from a bounded run log.
Log metrics are rounded to two decimals; exact pooled metrics/predictions only if full run completes.
"""

from pathlib import Path
import re, json
import pandas as pd

root = Path("outputs")
log = Path("logs/benchmark_svr_full.log").read_text()
p = re.compile(
    r"^(\S+) (\S+) rbf_svr_rpm_full: fit=(\d+) MAE=([\d.]+) RMSE=([\d.]+) MAPE=([\d.]+)% time=([\d.]+)s$",
    re.M,
)
protocol = json.loads((root / "benchmark_protocol.json").read_text())
splits = {(r["fold"], r["scenario"]): r["test_rows"] for r in protocol["splits"]}
out = []
for fold, scenario, fit, mae, rmse, mape, seconds in p.findall(log):
    out.append(
        {
            "fold": fold,
            "scenario": scenario,
            "model": "rbf_svr_rpm_full",
            "training_rows": int(fit),
            "test_rows": splits[(fold, scenario)],
            "MAE": float(mae),
            "RMSE": float(rmse),
            "MAPE_pct": float(mape),
            "fit_predict_seconds": float(seconds),
            "precision": "rounded log values",
        }
    )
pd.DataFrame(out).to_csv(root / "benchmark_svr_full_completed_folds.csv", index=False)
print(
    json.dumps(
        {
            "completed_folds": len(out),
            "expected_folds": 6,
            "full_exact_results_available": (
                root / "benchmark_svr_full_pooled_metrics.csv"
            ).is_file(),
            "completed": out,
        },
        indent=2,
    )
)
