import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
const money = (n) =>
  new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(
    n,
  );
const initial = {
  pickup: "Lexington",
  delivery: "Fort Wayne",
  distance: "360",
  equipment: "Dry Van",
  weight: "32000",
  date: "2025-12-01",
  pickup_other: "",
  delivery_other: "",
  pickup_lat: "",
  pickup_lon: "",
  delivery_lat: "",
  delivery_lon: "",
  actual_rate: "",
};
const numeric = [
  "distance",
  "weight",
  "pickup_lat",
  "pickup_lon",
  "delivery_lat",
  "delivery_lon",
  "actual_rate",
];
async function api(path, params) {
  const r = await fetch(path, params),
    j = await r.json();
  if (!r.ok)
    throw Error(
      typeof j.detail === "string"
        ? j.detail
        : Array.isArray(j.detail)
          ? j.detail
              .map((x) => x.loc.slice(1).join(".") + ": " + x.msg)
              .join("; ")
          : "Request failed",
    );
  return j;
}
function Chart({ rows }) {
  const data = [...rows].reverse().slice(-12);
  if (!data.length)
    return (
      <div className="chart-empty">
        Make an estimate to see real local history here.
      </div>
    );
  const max =
    Math.max(
      ...data.flatMap((r) => [r.estimated_rate, r.actual_rate ?? 0]),
      1,
    ) * 1.1;
  const W = 720,
    H = 235,
    b = 38,
    p = 55,
    x = (i) => p + ((i + 0.5) * (W - p - 20)) / data.length,
    y = (v) => H - b - (v / max) * (H - b - 18);
  return (
    <div className="chart-wrap">
      <div className="legend">
        <span className="l-est">Estimate</span>
        <span className="l-act">Actual quote (if entered)</span>
      </div>
      <svg
        viewBox={"0 0 " + W + " " + H}
        role="img"
        aria-label="Recent shipment prediction and optional actual quotes in USD. Each group is a different shipment."
        preserveAspectRatio="xMidYMid meet"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <g key={f}>
            <line
              x1={p}
              x2={W - 10}
              y1={y(f * max)}
              y2={y(f * max)}
              stroke="#d9e4e6"
            />
            <text
              x={p - 6}
              y={y(f * max) + 4}
              fontSize="11"
              textAnchor="end"
              fill="#5d7279"
            >
              {"$" + Math.round(f * max).toLocaleString()}
            </text>
          </g>
        ))}
        {data.map((r, i) => {
          const bw = Math.min(18, (W - p - 20) / data.length / 3);
          return (
            <g key={r.id}>
              <rect
                x={x(i) - bw}
                y={y(r.estimated_rate)}
                width={bw - 1}
                height={H - b - y(r.estimated_rate)}
                fill="#007f84"
                rx="2"
              >
                <title>
                  {r.pickup +
                    " → " +
                    r.delivery +
                    " estimate " +
                    money(r.estimated_rate)}
                </title>
              </rect>
              {r.actual_rate !== null && (
                <rect
                  x={x(i)}
                  y={y(r.actual_rate)}
                  width={bw - 1}
                  height={H - b - y(r.actual_rate)}
                  fill="#f0b758"
                  rx="2"
                >
                  <title>{"Actual " + money(r.actual_rate)}</title>
                </rect>
              )}
              <text
                x={x(i)}
                y={H - 17}
                fontSize="10"
                textAnchor="middle"
                fill="#5d7279"
              >
                #{r.id}
              </text>
            </g>
          );
        })}
      </svg>
      <p>
        Recent saved records, not a time-series forecast. Missing actual quotes
        are intentionally absent.
      </p>
    </div>
  );
}
function App() {
  const [form, setForm] = useState(initial),
    [options, setOptions] = useState({ cities: [], equipment: ["Dry Van"] }),
    [note, setNote] = useState(
      "Example: 360 miles. Editable; not live routing.",
    ),
    [result, setResult] = useState(null),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(false),
    [history, setHistory] = useState([]),
    [historyError, setHistoryError] = useState(""),
    [coords, setCoords] = useState(false),
    [monitor, setMonitor] = useState(null),
    [alternate, setAlternate] = useState({
      equipment: "",
      weight: "",
      distance: "",
    }),
    [scenario, setScenario] = useState(null),
    [scenarioError, setScenarioError] = useState(""),
    [scenarioLoading, setScenarioLoading] = useState(false),
    [bench, setBench] = useState(null);
  // Ignore stale route-distance responses if the user changes route or edits mileage.
  const request = useRef(0);
  const refresh = async () => {
    try {
      const r = await api("/api/history?limit=20");
      setHistory(r.history);
      setMonitor(r.monitoring);
      setHistoryError("");
    } catch (e) {
      setHistoryError(e.message);
    }
  };
  useEffect(() => {
    api("/api/options")
      .then(setOptions)
      .catch((e) => setError(e.message));
    refresh();
    api("/api/benchmark")
      .then(setBench)
      .catch(() => setBench({ available: false, rows: [] }));
  }, []);
  async function typical(p, d) {
    const id = ++request.current;
    if (p === "__other__" || d === "__other__") {
      setForm((s) => ({ ...s, distance: "" }));
      setNote("New city: enter actual road miles manually.");
      return;
    }
    setNote("Checking observed training lane…");
    try {
      const r = await api(
        "/api/route-distance?" +
          new URLSearchParams({ pickup: p, delivery: d }),
      );
      if (id !== request.current) return;
      setForm((s) => ({
        ...s,
        distance: r.available ? String(r.distance_miles) : "",
      }));
      setNote(
        r.available
          ? "Historical median (" +
              r.observations +
              " training loads). Editable; not live routing."
          : "No observed training lane. Enter actual road miles manually.",
      );
    } catch (e) {
      if (id === request.current) {
        setForm((s) => ({ ...s, distance: "" }));
        setNote("Route lookup unavailable. Enter actual road miles manually.");
      }
    }
  }
  const change = (key, value) => {
    setForm((s) => ({ ...s, [key]: value }));
    if (key === "distance") ++request.current;
    if (key === "pickup" || key === "delivery") {
      if (value === "__other__") setCoords(true);
      setForm((s) => ({
        ...s,
        [key + "_other"]: "",
        [key + "_lat"]: "",
        [key + "_lon"]: "",
      }));
      typical(
        key === "pickup" ? value : form.pickup,
        key === "delivery" ? value : form.delivery,
      );
    }
  };
  // Send only populated numeric fields; an optional quote is used for comparison.
  const payload = () => {
    const data = {};
    for (const [k, v] of Object.entries(form)) {
      if (k.endsWith("_other")) continue;
      if (numeric.includes(k)) {
        if (v !== "") data[k] = Number(v);
      } else data[k] = v === "__other__" ? form[k + "_other"] : v;
    }
    return data;
  };
  const compare = async () => {
    setScenarioError("");
    setScenario(null);
    setScenarioLoading(true);
    const d = { shipment: payload() };
    if (alternate.equipment) d.alternate_equipment = alternate.equipment;
    if (alternate.weight) d.alternate_weight = Number(alternate.weight);
    if (alternate.distance) d.alternate_distance = Number(alternate.distance);
    try {
      setScenario(
        await api("/api/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(d),
        }),
      );
    } catch (e) {
      setScenarioError(e.message);
    } finally {
      setScenarioLoading(false);
    }
  };
  const submit = async (e) => {
    e.preventDefault();
    setError("");
    setResult(null);
    setLoading(true);
    const data = payload();
    try {
      setResult(
        await api("/api/estimate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        }),
      );
      await refresh();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };
  const n = (key, label, min, step = "any", required = true, max) => (
    <label>
      {label}
      <input
        name={key}
        type="number"
        min={min}
        max={max}
        step={step}
        required={required}
        value={form[key]}
        onChange={(e) => change(key, e.target.value)}
      />
    </label>
  );
  const city = (key) => (
    <React.Fragment key={key}>
      <label>
        {key === "pickup" ? "Pickup" : "Delivery"} city
        <select
          name={key}
          value={form[key]}
          onChange={(e) => change(key, e.target.value)}
          required
        >
          {(options.cities.length ? options.cities : [initial[key]]).map(
            (c) => (
              <option key={c}>{c}</option>
            ),
          )}
          <option value="__other__">Other / new city…</option>
        </select>
      </label>
      {form[key] === "__other__" && (
        <label>
          New {key} city
          <input
            name={key + "_other"}
            required
            maxLength="100"
            value={form[key + "_other"]}
            onChange={(e) => change(key + "_other", e.target.value)}
          />
        </label>
      )}
    </React.Fragment>
  );
  const comparison = result?.comparison,
    actualCount = history.filter((x) => x.actual_rate !== null).length;
  return (
    <>
      <header className="top">
        <div>
          <span className="eyebrow">
            SPOTTER ASSESSMENT · OPTIONAL LOCAL DEMO
          </span>
          <h1>Freight Rate Estimator</h1>
          <p>
            Estimate a shipment's rate using the trained coordinate-based model.
          </p>
        </div>
        <span className="badge">● LOCAL MODEL · SQLITE</span>
      </header>
      <main>
        <section className="card">
          <div className="section-title">
            <span className="step">01</span>
            <div>
              <h2>Shipment details</h2>
              <p>
                Choose a route and load details. Known cities use training
                coordinates.
              </p>
            </div>
          </div>
          <form id="shipment" onSubmit={submit}>
            <div className="grid">
              {city("pickup")}
              {city("delivery")}
              <div>
                {n("distance", "Distance (miles)", 0.01)}
                <button
                  className="route-button"
                  type="button"
                  onClick={() => typical(form.pickup, form.delivery)}
                >
                  Use typical route distance
                </button>
                <small id="route-note">{note}</small>
              </div>
              <label>
                Equipment
                <select
                  name="equipment"
                  value={form.equipment}
                  onChange={(e) => change("equipment", e.target.value)}
                >
                  {options.equipment.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
              </label>
              {n("weight", "Weight (lb)", 0.01)}
              <label>
                Shipment date
                <input
                  name="date"
                  type="date"
                  required
                  value={form.date}
                  onChange={(e) => change("date", e.target.value)}
                />
              </label>
            </div>
            <details
              open={coords}
              onToggle={(e) => setCoords(e.currentTarget.open)}
            >
              <summary>Coordinates for new cities</summary>
              <p>
                Leave blank for known cities. New cities need both coordinates;
                no locations are guessed.
              </p>
              <div className="grid">
                {n(
                  "pickup_lat",
                  "Pickup latitude",
                  -90,
                  "any",
                  form.pickup === "__other__",
                  90,
                )}
                {n(
                  "pickup_lon",
                  "Pickup longitude",
                  -180,
                  "any",
                  form.pickup === "__other__",
                  180,
                )}
                {n(
                  "delivery_lat",
                  "Delivery latitude",
                  -90,
                  "any",
                  form.delivery === "__other__",
                  90,
                )}
                {n(
                  "delivery_lon",
                  "Delivery longitude",
                  -180,
                  "any",
                  form.delivery === "__other__",
                  180,
                )}
              </div>
            </details>
            <div className="actual">
              {n(
                "actual_rate",
                "Actual quote (USD) — optional",
                0.01,
                "any",
                false,
              )}
            </div>
            <button type="submit" disabled={loading}>
              {loading ? "Estimating…" : "Estimate freight rate"}{" "}
              <span aria-hidden="true">→</span>
            </button>
            {error && (
              <p id="error" role="alert">
                {error}
              </p>
            )}
          </form>
        </section>
        <section className="card result">
          <div className="section-title">
            <span className="step">02</span>
            <div>
              <h2>Model estimate</h2>
              <p>Predictions in US dollars.</p>
            </div>
          </div>
          {!result ? (
            <div id="empty">
              <span className="placeholder">—</span>
              <p>Submit the shipment details to calculate an estimate.</p>
            </div>
          ) : (
            <div id="results" aria-live="polite">
              <div className="output-label">ESTIMATED TOTAL</div>
              <div id="estimate" className="estimate">
                {money(result.estimated_rate)}
              </div>
              <div className="range-panel">
                <span>EMPIRICAL 90% RANGE</span>
                <strong>
                  {money(result.range.low_usd)} – {money(result.range.high_usd)}
                </strong>
                <small>
                  Early residual calibration; not a guarantee. Later{" "}
                  {result.range.calibration_group.replace("_", " ")} diagnostic
                  coverage{" "}
                  {(100 * result.range.later_diagnostic_coverage).toFixed(1)}%.
                </small>
              </div>
              <div className="rpm">
                <span>Rate per mile</span>
                <strong>{money(result.rate_per_mile)}</strong>
              </div>
              <div className="source">
                Pickup: {result.coordinate_source.pickup} · Delivery:{" "}
                {result.coordinate_source.delivery}
              </div>
              {comparison && (
                <div id="comparison">
                  <h3>Comparison with your actual quote</h3>
                  <dl>
                    <div>
                      <dt>Actual quote</dt>
                      <dd>{money(comparison.actual_rate)}</dd>
                    </div>
                    <div>
                      <dt>Absolute difference</dt>
                      <dd>{money(comparison.absolute_error)}</dd>
                    </div>
                    <div>
                      <dt>Absolute percentage error</dt>
                      <dd>{comparison.absolute_pct_error.toFixed(2)}%</dd>
                    </div>
                  </dl>
                </div>
              )}
              <div className="note">
                <strong>Route data status</strong>
                <p>
                  {result.input_monitoring.unseen_city
                    ? "Unseen city; "
                    : "Known cities; "}
                  {result.input_monitoring.unseen_lane
                    ? "unseen lane: no historical observations."
                    : result.input_monitoring.training_lane_observations +
                      " prior lane observations."}
                </p>
              </div>
              <details className="explanation">
                <summary>Model explanation (SHAP, USD)</summary>
                <p>
                  Baseline {money(result.explanation.baseline_usd)}. Top
                  contribution values are additive model attributions, not
                  causal effects.
                </p>
                {result.explanation.contributions.slice(0, 6).map((c) => (
                  <div className="shap-row" key={c.feature}>
                    <span>{c.feature.replaceAll("_", " ")}</span>
                    <strong className={c.value_usd >= 0 ? "plus" : "minus"}>
                      {c.value_usd >= 0 ? "+" : ""}
                      {money(c.value_usd)}
                    </strong>
                  </div>
                ))}
                <p>
                  All contributions + baseline ={" "}
                  {money(result.explanation.reconstructed_usd)} (verified).
                  Remaining smaller contributions are included in the
                  calculation.
                </p>
              </details>
              <ul id="warnings">
                {result.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            </div>
          )}
          <div className="note">
            <strong>Estimates, not guarantees.</strong>
            <p>
              Trained January–October 2025. Actual final validation prices were
              not supplied. A single estimate's accuracy depends on the real
              price.
            </p>
          </div>
        </section>
      </main>
      <section className="card history-card">
        <div className="section-title">
          <span className="step">03</span>
          <div>
            <h2>What-if shipment comparison</h2>
            <p>
              Compare against the current form using the same route and date. No
              history is saved.
            </p>
          </div>
        </div>
        <div className="grid scenario-grid">
          <label>
            Alternate equipment
            <select
              value={alternate.equipment}
              onChange={(e) =>
                setAlternate((s) => ({ ...s, equipment: e.target.value }))
              }
            >
              <option value="">Keep current equipment</option>
              {options.equipment.map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </label>
          <label>
            Alternate weight (lb)
            <input
              type="number"
              min=".01"
              step="any"
              placeholder="Keep current weight"
              value={alternate.weight}
              onChange={(e) =>
                setAlternate((s) => ({ ...s, weight: e.target.value }))
              }
            />
          </label>
          <label>
            Alternate road miles
            <input
              type="number"
              min=".01"
              step="any"
              placeholder="Keep current miles"
              value={alternate.distance}
              onChange={(e) =>
                setAlternate((s) => ({ ...s, distance: e.target.value }))
              }
            />
          </label>
        </div>
        <button
          className="compare-button"
          type="button"
          onClick={compare}
          disabled={scenarioLoading}
        >
          {scenarioLoading ? "Comparing…" : "Compare scenarios"} →
        </button>
        {scenarioError && (
          <p role="alert" id="error">
            {scenarioError}
          </p>
        )}
        {scenario && (
          <div className="scenario-result" aria-live="polite">
            <div>
              <span>Current scenario</span>
              <strong>{money(scenario.baseline.estimated_rate)}</strong>
              <small>
                {money(scenario.baseline.range.low_usd)} –{" "}
                {money(scenario.baseline.range.high_usd)}
              </small>
            </div>
            <div>
              <span>Alternate scenario</span>
              <strong>{money(scenario.alternate.estimated_rate)}</strong>
              <small>
                {money(scenario.alternate.range.low_usd)} –{" "}
                {money(scenario.alternate.range.high_usd)}
              </small>
            </div>
            <div>
              <span>Estimated change</span>
              <strong>
                {scenario.delta_usd >= 0 ? "+" : ""}
                {money(scenario.delta_usd)}
              </strong>
              <small>Not a guaranteed price change.</small>
            </div>
          </div>
        )}
      </section>
      <section className="card history-card">
        <div className="section-title">
          <span className="step">04</span>
          <div>
            <h2>Local prediction history</h2>
            <p>
              Successful estimates are stored in SQLite, never sent to an
              external service.
            </p>
          </div>
          <button className="route-button" type="button" onClick={refresh}>
            Refresh
          </button>
        </div>
        <div className="stat-grid">
          <div>
            <span>Saved estimates</span>
            <strong>{monitor?.total_predictions ?? history.length}</strong>
          </div>
          <div>
            <span>Quote-entered records</span>
            <strong>{monitor?.quote_entered_rows ?? actualCount}</strong>
          </div>
          <div>
            <span>Quote-entered MAE only</span>
            <strong>
              {monitor?.quote_entered_mae_usd == null
                ? "—"
                : money(monitor.quote_entered_mae_usd)}
            </strong>
          </div>
          <div>
            <span>Unseen-city records</span>
            <strong>{monitor?.unseen_city_rows ?? 0}</strong>
          </div>
          <div>
            <span>Unseen-lane records</span>
            <strong>{monitor?.unseen_lane_rows ?? 0}</strong>
          </div>
          <div>
            <span>Latest estimate</span>
            <strong>
              {history.length ? money(history[0].estimated_rate) : "—"}
            </strong>
          </div>
        </div>
        <p className="monitor-note">
          Quote-entered error is a local convenience statistic, not
          representative validation accuracy. Invalid or missing coordinates for
          new cities prevent saving a prediction.
        </p>
        {monitor?.routes_needing_data?.length > 0 && (
          <div className="route-monitor">
            <strong>Routes needing more data (absent from training)</strong>
            <ul>
              {monitor.routes_needing_data.map((x) => (
                <li key={x.pickup + "→" + x.delivery}>
                  {x.pickup} → {x.delivery}: {x.records} local record(s)
                </li>
              ))}
            </ul>
          </div>
        )}
        <Chart rows={history} />
        {historyError && <p role="alert">{historyError}</p>}
        {history.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Route / shipment date</th>
                  <th>Miles</th>
                  <th>Equipment</th>
                  <th>Estimate</th>
                  <th>Actual</th>
                  <th>Absolute error</th>
                </tr>
              </thead>
              <tbody>
                {history.map((r) => (
                  <tr key={r.id}>
                    <td>
                      {r.pickup} → {r.delivery} · {r.shipment_date}
                    </td>
                    <td>{r.distance_miles}</td>
                    <td>{r.equipment}</td>
                    <td>{money(r.estimated_rate)}</td>
                    <td>
                      {r.actual_rate === null ? "—" : money(r.actual_rate)}
                    </td>
                    <td>
                      {r.absolute_error === null
                        ? "—"
                        : money(r.absolute_error)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      <section className="card history-card">
        <div className="section-title">
          <span className="step">05</span>
          <div>
            <h2>Model benchmark</h2>
            <p>
              Precomputed, matching early temporal and held-out-city evaluation;
              the deployed model is unchanged.
            </p>
          </div>
        </div>
        {bench?.available ? (
          <>
            <div className="bench-note">
              <strong>Selected: CatBoost (coordinate-only)</strong>
              <p>
                Read-only results, MAE/RMSE in USD and MAPE in %. Times are
                measured CPU fit + prediction wall time; hardware and concurrent
                workloads affect them. RBF (6k cap) has fewer fit rows. Full RBF
                early rows may be approximate aggregates of rounded fold logs if
                the bounded run did not finish later diagnostics.
              </p>
            </div>
            {["early_temporal", "early_cold_city"].map((sc) => (
              <div className="bench-section" key={sc}>
                <h3>
                  {sc === "early_temporal"
                    ? "Early temporal folds (14,454 rows)"
                    : "Early withheld-city folds (3,058 rows)"}
                </h3>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>MAE ($)</th>
                        <th>RMSE ($)</th>
                        <th>MAPE (%)</th>
                        <th>Fit + predict (s)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {bench.rows
                        .filter((r) => r.scenario === sc)
                        .sort((a, b) => a.MAE - b.MAE)
                        .map((r) => (
                          <tr
                            key={r.model}
                            className={
                              r.model === "catboost_rpm_geo_only"
                                ? "selected-row"
                                : ""
                            }
                          >
                            <td>
                              {{
                                median_rpm: "Global median RPM",
                                equipment_median_rpm: "Equipment median RPM",
                                catboost_rpm_geo_only: "CatBoost · selected",
                                xgboost_rpm_mae: "XGBoost",
                                lightgbm_rpm_mae: "LightGBM",
                                random_forest_rpm: "Random Forest",
                                linear_svr_rpm: "Linear SVR",
                                rbf_svr_rpm_cap6000: "RBF SVR · 6k cap",
                                rbf_svr_rpm_full:
                                  "RBF SVR · full" +
                                  (r.precision?.startsWith("approximate")
                                    ? " (rounded logs)"
                                    : ""),
                              }[r.model] || r.model}
                            </td>
                            <td>{money(r.MAE)}</td>
                            <td>{money(r.RMSE)}</td>
                            <td>{r.MAPE_pct.toFixed(2)}</td>
                            <td>{r.fit_predict_seconds.toFixed(2)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </>
        ) : (
          <p>
            Precomputed benchmark results unavailable. No training is performed
            here.
          </p>
        )}
      </section>
      <footer>
        Optional assessment demonstration · Runs on your computer · SQLite
        history remains local.
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
