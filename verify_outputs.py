"""Independently verify exact employer input copies, replay model, and run unchanged scorer."""

from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import pandas as pd, numpy as np, joblib
from freight_model import matched_predictions

ORIGIN_HASHES = {"score.py": "f73af4f34acf0c43cdd6e2cd6b2c0ec8b9da4420fd6fdcd69bd86e14d4868634"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--outputs", default="outputs")
    a = p.parse_args()
    data = Path(a.data_dir)
    out = Path(a.outputs)
    root = Path(__file__).resolve().parent
    scorer = root / "score.py"
    assert sha(scorer) == ORIGIN_HASHES["score.py"], "Employer scorer bytes differ"
    hashes = json.load(open(out / "data_audit.json"))["sha256_original_data"]
    for key, name in {
        "train": "train_test.csv",
        "validation": "validation.csv",
        "template": "validation_predictions_template.csv",
        "chart": "december_chart_inputs.csv",
    }.items():
        assert sha(data / name) == hashes[key], f"Input bytes differ: {name}"
    val = pd.read_csv(data / "validation.csv")
    temp = pd.read_csv(data / "validation_predictions_template.csv")
    chart = pd.read_csv(data / "december_chart_inputs.csv")
    saved = pd.read_csv(out / "validation_predictions.csv")
    dc = pd.read_csv(out / "december_chart_inputs.csv")
    net = joblib.load(out / "final_model.joblib")
    replay = matched_predictions(temp, val, net.predict(val))
    cp = net.predict(chart)
    assert (
        list(saved.columns) == ["load_id", "predicted_rate"]
        and len(saved) == 12000
        and saved.load_id.equals(temp.load_id)
    )
    assert (
        np.isfinite(saved.predicted_rate).all()
        and (saved.predicted_rate > 0).all()
        and saved.load_id.nunique() == 12000
    )
    assert len(dc) == 31 and list(dc.columns) == list(chart.columns)
    assert np.allclose(
        replay.predicted_rate, saved.predicted_rate, rtol=0, atol=1e-6
    ) and np.allclose(cp, dc.predicted_rate, rtol=0, atol=1e-6)
    assert dc.drop(columns="predicted_rate").equals(
        chart.drop(columns="predicted_rate")
    ), "Fixed December inputs changed"
    r = subprocess.run(
        [
            sys.executable,
            str(scorer),
            "--predictions",
            str(out / "validation_predictions.csv"),
            "--december-predictions",
            str(out / "december_chart_inputs.csv"),
            "--output-dir",
            str(out / "verification_scorer"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print("Employer score.py SHA256 matches original:", sha(scorer))
    print("All 4 original CSV hashes verified:", hashes)
    print("Model replay matches all 12,000+31 exported predictions within CSV rounding (1e-6).")
    print(r.stdout.strip())
    print("All component checks passed.")
