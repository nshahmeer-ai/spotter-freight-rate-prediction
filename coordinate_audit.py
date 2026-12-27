"""Audit coordinate availability without using any target labels."""

import argparse, json
from pathlib import Path
import pandas as pd
from freight_model import FeatureBuilder


def audit(tr, va, ch):
    fb = FeatureBuilder(raw_geo=True).fit(tr)
    known = set(tr.pickup) | set(tr.delivery)
    out = {}
    for label, z in [("train", tr), ("unlabelled_validation", va), ("chart", ch)]:
        novel = ~z.pickup.isin(known) | ~z.delivery.isin(known)
        x = fb.transform(z)
        v = {}
        for p in ("pickup", "delivery"):
            raw = (
                (
                    pd.to_numeric(z[p + "_lat"], errors="coerce").between(-90, 90)
                    & pd.to_numeric(z[p + "_lon"], errors="coerce").between(-180, 180)
                )
                if p + "_lat" in z and p + "_lon" in z
                else pd.Series(False, index=z.index)
            )
            knownmap = z[p].isin(fb.geography)
            conflict = (
                raw
                & knownmap
                & (
                    (z[p].map({k: v["lat"] for k, v in fb.geography.items()}) - z[p + "_lat"]).abs()
                    > 1e-6
                )
                if p + "_lat" in z
                else pd.Series(False, index=z.index)
            )
            v[p] = {
                "valid_raw_pairs": int(raw.sum()),
                "lookup_fallback_pairs": int((~raw & knownmap).sum()),
                "unavailable_pairs": int((~raw & ~knownmap).sum()),
                "known_city_latitude_disagreement": int(conflict.sum()),
                "unseen_city_valid_raw_pairs": int((raw & ~knownmap).sum()),
            }
        out[label] = {
            "rows": len(z),
            "unseen_either_city_global": int(novel.sum()),
            "both_geo_available": int(
                (x.pickup_geo_unknown.eq(0) & x.delivery_geo_unknown.eq(0)).sum()
            ),
            "coordinate_sources": v,
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output", default="outputs/coordinate_audit.json")
    a = p.parse_args()
    d = Path(a.data_dir)
    out = audit(
        *(
            pd.read_csv(d / n)
            for n in ("train_test.csv", "validation.csv", "december_chart_inputs.csv")
        )
    )
    Path(a.output).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
