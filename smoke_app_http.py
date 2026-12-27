"""Actual localhost HTTP and restart persistence test using a temporary SQLite database."""

import argparse, subprocess, sys, time, urllib.request, json, os, tempfile, re
from pathlib import Path
from init_db import initialize, connect, DEFAULT_DB
from contextlib import closing

DEFAULT = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360,
    "equipment": "Dry Van",
    "weight": 32000,
    "date": "2025-12-01",
    "actual_rate": 900,
}
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
root = "http://127.0.0.1:8000"


def get(path):
    return op.open(root + path, timeout=2)


def write(payload):
    return json.load(
        op.open(
            urllib.request.Request(
                root + "/api/estimate",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=5,
        )
    )


def start(db, log, port):
    p = subprocess.Popen(
        [sys.executable, "app.py", "--port", str(port)],
        stdout=log,
        stderr=subprocess.STDOUT,
        env={**os.environ, "FREIGHT_DB_PATH": str(db)},
    )
    for _ in range(30):
        if p.poll() is not None:
            raise RuntimeError("Server exited")
        try:
            r = get("/")
            assert r.status == 200
            return p
        except OSError:
            time.sleep(0.4)
    p.terminate()
    p.wait(timeout=15)
    raise RuntimeError("Loopback server unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    root = f"http://127.0.0.1:{args.port}"
    Path("logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d, open("logs/app_server_http.log", "w") as log:
        db = Path(d) / "demo.sqlite3"
        print("Seed:", initialize(db))
        p = start(db, log, args.port)
        try:
            html = get("/").read().decode()
            assert 'id="root"' in html
            paths = re.findall(r'(?:src|href)="(/static/assets/[^"]+)"', html)
            assert len(paths) >= 2
            for path in paths:
                assert get(path).status == 200
            assert json.load(get("/api/history"))["history"] == []
            j = write(DEFAULT)
            assert abs(j["estimated_rate"] - 822.0453505340208) < 1e-9
            assert j["comparison"]["actual_rate"] == 900
            print("First process estimate:", j["estimated_rate"], "history id", j["history_id"])
        finally:
            p.terminate()
            p.wait(timeout=15)
        p = start(db, log, args.port)
        try:
            h = json.load(get("/api/history"))["history"]
            assert len(h) == 1 and h[0]["id"] == j["history_id"] and h[0]["actual_rate"] == 900
            print("After process restart, persisted prediction:", h[0])
        finally:
            p.terminate()
            p.wait(timeout=15)
    with closing(connect(DEFAULT_DB)) as c:
        assert c.execute("SELECT count(*) FROM prediction_history").fetchone()[0] == 0
        print(
            "Bundled DB remains empty; SQLite integrity:",
            c.execute("PRAGMA integrity_check").fetchone()[0],
        )
    print("Live HTTP, React asset and process-restart persistence checks passed.")
