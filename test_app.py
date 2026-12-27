"""Exercise the local application against the selected checkpoint without binding a server."""

import unittest, math, pandas as pd, os, tempfile
from pathlib import Path
from contextlib import closing
from init_db import initialize, connect

_TMP = tempfile.TemporaryDirectory()
os.environ["FREIGHT_DB_PATH"] = str(Path(_TMP.name) / "test.sqlite3")
from fastapi.testclient import TestClient
from app import app, MODEL, ROOT, DB_PATH

DEFAULT = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360,
    "equipment": "Dry Van",
    "weight": 32000,
    "date": "2025-12-01",
}


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_html_and_static(self):
        import re

        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Freight Rate Estimator", r.text)
        self.assertIn('id="root"', r.text)
        assets = re.findall(r'(?:src|href)="(/static/assets/[^"]+)"', r.text)
        self.assertGreaterEqual(len(assets), 2)
        for f in assets:
            a = self.client.get(f)
            self.assertEqual(a.status_code, 200)
            if f.endswith(".js"):
                self.assertIn("Local prediction history", a.text)
                self.assertIn("Other / new city", a.text)
                self.assertIn("/api/route-distance", a.text)

    def test_benchmark_read_only(self):
        before = self.client.get("/api/history").json()["monitoring"]["total_predictions"]
        r = self.client.get("/api/benchmark")
        self.assertEqual(r.status_code, 200)
        j = r.json()
        if (ROOT / "outputs/benchmark_all_models_pooled.csv").exists():
            self.assertTrue(j["available"])
            self.assertIn("catboost_rpm_geo_only", j["summary"]["official_model_unchanged"])
            self.assertTrue(any(z["model"] == "linear_svr_rpm" for z in j["rows"]))
            self.assertTrue(any(z["model"] == "lightgbm_rpm_mae" for z in j["rows"]))
        self.assertEqual(
            before, self.client.get("/api/history").json()["monitoring"]["total_predictions"]
        )

    def test_options(self):
        o = self.client.get("/api/options").json()
        self.assertEqual(len(o["cities"]), 64)
        self.assertIn("Lexington", o["cities"])
        self.assertIn("Dry Van", o["equipment"])

    def test_typical_route_median_and_unknown(self):
        t = pd.read_csv(ROOT / "data/train_test.csv")
        v = t.loc[t.pickup.eq("Lexington") & t.delivery.eq("Fort Wayne"), "distance"]
        r = self.client.get(
            "/api/route-distance", params={"pickup": "Lexington", "delivery": "Fort Wayne"}
        )
        self.assertEqual(r.status_code, 200)
        j = r.json()
        self.assertTrue(j["available"])
        self.assertEqual(j["distance_miles"], float(v.median()))
        self.assertEqual(j["observations"], len(v))
        self.assertIn("not live routing", j["source"])
        for p, d in [("Unknown", "Fort Wayne"), ("Lexington", "Lexington")]:
            j = self.client.get("/api/route-distance", params={"pickup": p, "delivery": d}).json()
            self.assertFalse(j["available"])
            self.assertIsNone(j["distance_miles"])

    def test_prediction_matches_model_and_chart(self):
        r = self.client.post("/api/estimate", json=DEFAULT)
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        direct = float(MODEL.predict(pd.DataFrame([DEFAULT]))[0])
        self.assertAlmostEqual(j["estimated_rate"], direct, places=10)
        chart = pd.read_csv(ROOT / "outputs/december_chart_inputs.csv")
        self.assertAlmostEqual(j["estimated_rate"], chart.predicted_rate.iloc[0], places=5)
        self.assertAlmostEqual(j["rate_per_mile"], direct / 360, places=10)
        self.assertIsNone(j["comparison"])
        self.assertEqual(j["coordinate_source"]["pickup"], "training lookup")

    def test_actual_is_optional_and_not_feature(self):
        a = self.client.post("/api/estimate", json=DEFAULT).json()
        b = self.client.post("/api/estimate", json={**DEFAULT, "actual_rate": 900}).json()
        self.assertEqual(a["estimated_rate"], b["estimated_rate"])
        self.assertAlmostEqual(b["comparison"]["absolute_error"], abs(a["estimated_rate"] - 900))
        self.assertAlmostEqual(
            b["comparison"]["absolute_pct_error"], 100 * abs(a["estimated_rate"] - 900) / 900
        )

    def test_unseen_with_coords(self):
        z = {**DEFAULT, "pickup": "Unseen Example City", "pickup_lat": 40.1, "pickup_lon": -80.5}
        r = self.client.post("/api/estimate", json=z)
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        expected = MODEL.predict(pd.DataFrame([z]))[0]
        self.assertAlmostEqual(j["estimated_rate"], expected, places=10)
        self.assertEqual(j["coordinate_source"]["pickup"], "user supplied")
        self.assertTrue(j["warnings"])

    def test_invalid_cases(self):
        for fields in (
            {"distance": 0},
            {"weight": -1},
            {"date": "garbage"},
            {"equipment": "Unknown"},
            {"pickup": "Unseen"},
            {"pickup": "Unseen", "pickup_lat": 40},
            {"pickup": "Unseen", "pickup_lat": 91, "pickup_lon": 0},
            {"pickup_lat": 0, "pickup_lon": 0},
            {"actual_rate": 0},
            {"pickup": " "},
        ):
            with self.subTest(fields=fields):
                self.assertEqual(
                    self.client.post("/api/estimate", json={**DEFAULT, **fields}).status_code, 422
                )

    def test_ranges_and_additive_shap(self):
        j = self.client.post("/api/estimate", json=DEFAULT).json()
        r = j["range"]
        e = j["explanation"]
        self.assertEqual(r["calibration_group"], "familiar")
        self.assertEqual(r["nominal_empirical_coverage"], 0.9)
        self.assertAlmostEqual(r["high_usd"] - j["estimated_rate"], 207.04288837848435)
        self.assertAlmostEqual(
            e["baseline_usd"] + sum(c["value_usd"] for c in e["contributions"]),
            j["estimated_rate"],
            places=7,
        )
        self.assertLess(e["absolute_additivity_error_usd"], 1e-6)
        cold = self.client.post(
            "/api/estimate",
            json={**DEFAULT, "pickup": "New Sample City", "pickup_lat": 41.0, "pickup_lon": -80.0},
        ).json()
        self.assertEqual(cold["range"]["calibration_group"], "cold_city")
        self.assertTrue(cold["input_monitoring"]["unseen_city"])
        self.assertTrue(cold["input_monitoring"]["unseen_lane"])

    def test_scenario_comparison_is_not_saved(self):
        before = self.client.get("/api/history").json()["monitoring"]["total_predictions"]
        r = self.client.post(
            "/api/compare",
            json={
                "shipment": DEFAULT,
                "alternate_equipment": "Reefer",
                "alternate_weight": 35000,
                "alternate_distance": 450,
            },
        )
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertFalse(j["saved"])
        direct = MODEL.predict(
            pd.DataFrame([{**DEFAULT, "equipment": "Reefer", "weight": 35000, "distance": 450}])
        )[0]
        self.assertAlmostEqual(j["alternate"]["estimated_rate"], direct, places=8)
        self.assertAlmostEqual(
            j["delta_usd"], j["alternate"]["estimated_rate"] - j["baseline"]["estimated_rate"]
        )
        self.assertEqual(
            before, self.client.get("/api/history").json()["monitoring"]["total_predictions"]
        )
        for extra in ({}, {"alternate_distance": 0}, {"alternate_equipment": "UNKNOWN"}):
            self.assertEqual(
                self.client.post("/api/compare", json={"shipment": DEFAULT, **extra}).status_code,
                422,
            )

    def test_monitoring_counts_quote_only_and_unseen(self):
        before = self.client.get("/api/history").json()["monitoring"]
        a = self.client.post("/api/estimate", json={**DEFAULT, "actual_rate": 900}).json()
        b = self.client.post(
            "/api/estimate",
            json={**DEFAULT, "pickup": "Monitor New City", "pickup_lat": 40, "pickup_lon": -80},
        ).json()
        after = self.client.get("/api/history").json()["monitoring"]
        self.assertEqual(after["total_predictions"], before["total_predictions"] + 2)
        self.assertEqual(after["quote_entered_rows"], before["quote_entered_rows"] + 1)
        self.assertEqual(after["unseen_city_rows"], before["unseen_city_rows"] + 1)
        self.assertEqual(after["unseen_lane_rows"], before["unseen_lane_rows"] + 1)
        expected = (
            (before["quote_entered_mae_usd"] or 0) * before["quote_entered_rows"]
            + a["comparison"]["absolute_error"]
        ) / after["quote_entered_rows"]
        self.assertAlmostEqual(after["quote_entered_mae_usd"], expected)
        self.assertTrue(
            any(r["pickup"] == "Monitor New City" for r in after["routes_needing_data"])
        )

    def test_history_persistence_and_invalid_not_stored(self):
        before = len(self.client.get("/api/history?limit=100").json()["history"])
        r = self.client.post("/api/estimate", json={**DEFAULT, "actual_rate": 900})
        self.assertEqual(r.status_code, 200)
        j = r.json()
        h = self.client.get("/api/history?limit=100").json()["history"]
        self.assertEqual(len(h), before + 1)
        self.assertEqual(h[0]["id"], j["history_id"])
        self.assertEqual(h[0]["actual_rate"], 900)
        self.assertAlmostEqual(h[0]["absolute_error"], j["comparison"]["absolute_error"])
        self.client.post("/api/estimate", json={**DEFAULT, "distance": -1})
        self.assertEqual(
            len(self.client.get("/api/history?limit=100").json()["history"]), before + 1
        )
        with closing(connect(DB_PATH)) as c:
            persisted = c.execute(
                "SELECT * FROM prediction_history WHERE id=?", (j["history_id"],)
            ).fetchone()
            self.assertIsNotNone(persisted)
            self.assertEqual(persisted["actual_rate"], 900)
        with TestClient(app) as client2:
            self.assertEqual(
                client2.get("/api/history").json()["history"][0]["id"], j["history_id"]
            )

    def test_fresh_database_and_reseed(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "fresh.sqlite3"
            counts = initialize(db)
            self.assertEqual(counts["cities"], 64)
            self.assertEqual(counts["history"], 0)
            self.assertGreater(counts["directed_routes"], 0)
            self.assertEqual(initialize(db), counts)
            with closing(connect(db)) as c:
                self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_unequal_case_known_city(self):
        r = self.client.post("/api/estimate", json={**DEFAULT, "pickup": "  lexington  "})
        self.assertEqual(r.status_code, 200, r.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
