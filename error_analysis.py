"""Descriptive held-out residual analysis; no training or filtering of headline metrics."""

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", default="outputs/holdout_predictions.csv")
    p.add_argument("--output", default="outputs/error_distribution.json")
    a = p.parse_args()
    x = pd.read_csv(a.predictions)
    ae = np.abs(x.residual)
    sq = x.residual**2
    cut = ae.quantile(0.99)
    tail = ae >= cut
    q = {
        "rows": len(x),
        "absolute_error_quantiles": {
            str(k): float(v) for k, v in ae.quantile([0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1]).items()
        },
        "absolute_error_at_least_1000_rows": int((ae >= 1000).sum()),
        "top_percentile_tail": {
            "rows": int(tail.sum()),
            "absolute_error_share": float(ae[tail].sum() / ae.sum()),
            "squared_error_share": float(sq[tail].sum() / sq.sum()),
        },
        "note": "Descriptive analysis only. All rows and extreme labels remain in headline holdout metrics; no post-hoc trimming or tuning.",
    }
    Path(a.output).write_text(json.dumps(q, indent=2))
    print(json.dumps(q, indent=2))
