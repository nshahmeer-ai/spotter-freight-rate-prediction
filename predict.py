"""Generate predictions from this assessment's trusted serialized fitted model."""

from pathlib import Path
import argparse, joblib, pandas as pd
from freight_model import matched_predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="outputs/final_model.joblib")
    p.add_argument("--input", required=True)
    p.add_argument("--kind", choices=["validation", "chart"], required=True)
    p.add_argument("--template", default="data/validation_predictions_template.csv")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    # Load only the locally created trusted joblib model. Never unpickle unknown artifacts.
    model = joblib.load(a.model)
    x = pd.read_csv(a.input)
    y = model.predict(x)
    if a.kind == "validation":
        result = matched_predictions(pd.read_csv(a.template), x, y)
    else:
        result = x.copy()
        result["predicted_rate"] = y
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False, float_format="%.6f")
    print(f"Wrote {len(result):,} rows to {out}")


if __name__ == "__main__":
    main()
