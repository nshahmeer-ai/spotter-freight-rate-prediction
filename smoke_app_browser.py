"""V3 real browser smoke test; uses only an isolated temporary SQLite database."""

import argparse, os, subprocess, sys, time, tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright
from init_db import initialize

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--chromium", default="/tmp/chromium")
    a = p.parse_args()
    Path("logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d, Path("logs/app_browser_server.log").open("w") as log:
        db = Path(d) / "browser.sqlite3"
        initialize(db)
        proc = subprocess.Popen(
            [sys.executable, "app.py", "--port", str(a.port)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "FREIGHT_DB_PATH": str(db)},
        )
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=a.chromium, args=["--no-sandbox", "--disable-dev-shm-usage"]
                )
                page = browser.new_page(
                    viewport={"width": 1440, "height": 1000}, device_scale_factor=1
                )
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                for _ in range(30):
                    try:
                        page.goto(f"http://127.0.0.1:{a.port}/", timeout=2000)
                        break
                    except Exception:
                        time.sleep(0.4)
                else:
                    raise RuntimeError("Local app could not load")
                page.locator('select[name="pickup"] option[value="__other__"]').wait_for(
                    state="attached"
                )
                page.locator('input[name="actual_rate"]').fill("900")
                page.get_by_role("button", name="Estimate freight rate").click()
                page.locator("#estimate").wait_for(state="visible")
                assert page.locator("#estimate").inner_text() == "$822.05"
                assert "EMPIRICAL 90% RANGE" in page.locator(".range-panel").inner_text()
                page.locator(".explanation summary").click()
                assert "verified" in page.locator(".explanation").inner_text()
                page.locator(".scenario-grid select").select_option("Reefer")
                page.get_by_role("button", name="Compare scenarios").click()
                page.locator(".scenario-result").wait_for(state="visible")
                assert page.locator(".scenario-result").get_by_text("Estimated change").is_visible()
                assert page.locator(".stat-grid strong").first.inner_text() == "1"
                page.get_by_role("heading", name="Model benchmark").wait_for(state="visible")
                page.get_by_text("CatBoost · selected", exact=True).first.wait_for(state="visible")
                assert page.get_by_text("Linear SVR", exact=True).first.is_visible()
                page.screenshot(path="outputs/demo_v3_browser_smoke.png", full_page=True)
                page.locator('select[name="pickup"]').select_option("__other__")
                page.locator('input[name="pickup_other"]').fill("Demo Unseen City")
                page.locator('input[name="pickup_lat"]').fill("40.1")
                page.locator('input[name="pickup_lon"]').fill("-80.5")
                page.locator('input[name="distance"]').fill("360")
                page.get_by_role("button", name="Estimate freight rate").click()
                page.locator("#results").wait_for(state="visible")
                assert "Unseen city" in page.locator("#results").inner_text()
                assert page.locator(".stat-grid strong").first.inner_text() == "2"
                assert not errors, errors
                print(
                    "V3 browser: estimate/range/SHAP, no-save comparison, actual history/graph, unseen route and monitoring passed; no JS errors."
                )
                browser.close()
        finally:
            proc.terminate()
            proc.wait(timeout=15)
