"""Local unit tests of input validation, leakage safeguards and ID-aligned output."""

import unittest
import numpy as np, pandas as pd
from freight_model import FeatureBuilder, RateRegressor, matched_predictions, validate_core


class SolutionTests(unittest.TestCase):
    @staticmethod
    def fixture():
        return pd.DataFrame(
            {
                "pickup": ["A", "B", "A"],
                "delivery": ["B", "A", "B"],
                "equipment": ["Dry Van", "Reefer", "Dry Van"],
                "distance": [100, 200, 150],
                "weight": [30000, 25000, 20000],
                "date": ["2025-01-01", "2025-01-02", "2025-01-03"],
                "pickup_lat": [34, 35, 34],
                "pickup_lon": [-80, -90, -80],
                "delivery_lat": [35, 34, 35],
                "delivery_lon": [-90, -80, -90],
                "posted_rate": [200, 500, 330],
            }
        )

    def test_weight_cleanup_train_only(self):
        train = self.fixture()
        fb = FeatureBuilder().fit(train)
        x = train.copy()
        x.loc[0, "weight"] = -999
        x.loc[1, "weight"] = np.nan
        y = fb.transform(x)
        self.assertEqual(y.weight_missing_or_nonpositive.tolist(), [1, 1, 0])
        self.assertEqual(y.weight_klb.tolist(), [25, 25, 20])
        self.assertEqual(fb.global_weight, 25000)

    def test_fixed_chart_schema_and_unseen_city(self):
        train = self.fixture()
        fb = FeatureBuilder().fit(train)
        chart = train[["pickup", "delivery", "equipment", "distance", "weight", "date"]].copy()
        y = fb.transform(chart)
        z = chart.copy()
        z.loc[0, "pickup"] = "UNSEEN"
        z["pickup_lat"] = 999
        z["market_index"] = 999
        z = fb.transform(z)
        self.assertListEqual(list(y.columns), list(z.columns))
        self.assertEqual(int(z.pickup_geo_unknown.iloc[0]), 1)
        self.assertTrue(np.isnan(z.pickup_lat.iloc[0]))
        self.assertEqual(y.pickup_lat.iloc[0], 34)

    def test_raw_geo_preserves_novel_city_and_fallback(self):
        train = self.fixture()
        fb = FeatureBuilder(raw_geo=True).fit(train)
        x = train.copy()
        x.loc[0, "pickup"] = "C"
        x.loc[0, ["pickup_lat", "pickup_lon"]] = [40, -100]
        x.loc[1, ["pickup_lat", "pickup_lon"]] = [999, -110]
        y = fb.transform(x)
        self.assertEqual(y.pickup_lat.iloc[0], 40)
        self.assertEqual(y.pickup_lon.iloc[0], -100)
        self.assertEqual(y.pickup_lat.iloc[1], 35)
        self.assertEqual(y.pickup_lon.iloc[1], -90)
        chart = x.drop(columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
        z = fb.transform(chart)
        self.assertTrue(np.isnan(z.pickup_lat.iloc[0]))
        self.assertEqual(z.pickup_lat.iloc[1], 35)

    def test_geo_only_removes_city_identity(self):
        x = self.fixture()
        fb = FeatureBuilder(raw_geo=True, geo_only=True).fit(x)
        y = fb.transform(x)
        self.assertFalse(any(c in y for c in ("pickup", "delivery", "lane")))
        self.assertIn("equipment", y)
        self.assertIn("pickup_lat", y)

    def test_baseline_positive_and_currency(self):
        fit = self.fixture()
        m = RateRegressor("median_rpm").fit(fit)
        y = m.predict(fit)
        self.assertTrue((y > 0).all())
        self.assertAlmostEqual(y[1] / 200, np.median(fit.posted_rate / fit.distance))

    def test_id_alignment(self):
        template = pd.DataFrame({"load_id": ["b", "a"], "predicted_rate": [np.nan, np.nan]})
        val = pd.DataFrame({"load_id": ["a", "b"]})
        p = matched_predictions(template, val, [12, 34])
        self.assertListEqual(p.predicted_rate.tolist(), [34, 12])
        with self.assertRaises(ValueError):
            matched_predictions(template, pd.DataFrame({"load_id": ["a", "a"]}), [12, 34])

    def test_reject_invalid_dates_and_distance(self):
        x = self.fixture()
        x.loc[0, "distance"] = 0
        with self.assertRaises(ValueError):
            validate_core(x)
        x = self.fixture()
        x.loc[0, "date"] = "garbage"
        with self.assertRaises(ValueError):
            validate_core(x)


if __name__ == "__main__":
    unittest.main(verbosity=2)
