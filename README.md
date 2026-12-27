# Spotter Freight Rate Prediction Challenge

CPU-based freight rate estimation with a reproducible temporal evaluation, a fixed December forecast, and an optional local React dashboard.

## Quick start

Requirements: Python 3.12 recommended (3.11+), Node.js 20+ for rebuilding the frontend. No GPU or external data service is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_assessment.py --threads 4
python test_solution.py
python verify_outputs.py
```

Windows users can activate with `.venv\Scripts\activate`. The private review archive contains the authorized challenge inputs. For a fresh public clone, first supply the four original CSVs in `data/`, and the original employer `score.py` at the project root (see `data/README.md`). No raw employer data, model weights, or scorer source is distributed in the public repository.

### Required output files

- `validation_predictions.csv`: 12,000 load IDs and rates in the employer template order.
- `outputs/december_chart_inputs.csv`: fixed 31-day December inputs plus predicted rate.
- `outputs/scorer_results/candidate_december.png`: fixed-route forecast chart rendered by the unmodified evaluator.

The final validation labels are withheld by Spotter. The chart is a forecast rather than an observed rate series.

### Prediction replay

```bash
python predict.py --kind validation --input data/validation.csv --output outputs/reloaded_validation_predictions.csv
python predict.py --kind chart --input data/december_chart_inputs.csv --output outputs/reloaded_december_chart_inputs.csv
python verify_outputs.py
```

The verifier checks the SHA-256 of all original inputs and scorer, validates one-to-one ID order, preserves fixed chart inputs, checks positive finite rates, compares replayed predictions with exports to CSV rounding precision, and executes the original scorer. Only load trusted local model checkpoints.

## Modeling approach

The model predicts USD per road mile, then multiplies by road distance. It uses equipment, weight, road distance, geographic distance, road ratio and calendar features. Imputation and location lookups are fit only on the training portion; physically valid input-coordinate pairs take precedence. Unseen cities use provided coordinates rather than inferred labels. IDs, outcome-derived features, and fields absent from the fixed chart are excluded from prediction.

Four CatBoost variants share the same CPU hyperparameters (425 iterations, depth 6, learning rate 0.055, L2 6 and seed 2025). Model selection uses early expanding chronological folds and deterministic withheld-city stress folds. A variant must keep temporal MAE within 102% of the reference model and cold-city MAE within 95%; the qualifying model with the lowest mean normalized MAE is selected. If none qualify, retain the reference. The selection is locked before the previously inspected September–October diagnostic. The official selected model for this dataset is the geographic-only CatBoost regression, without city/lane identity categories.

Evaluation details, folds, model selection and final artifact checks are generated in `outputs/` by the training command. September–October diagnostics are not a blind external test. No final-label accuracy is claimed.

## Optional dashboard

The local dashboard uses React, FastAPI and SQLite. It provides shipment estimates, editable historical route-distance suggestions, location validation, empirical residual ranges, local CatBoost SHAP attributions, non-persistent what-if comparisons, and private prediction history. Optional actual quotes are for comparisons only and never enter the prediction model.

On an already trained private review archive, install application dependencies and launch directly:

```bash
python -m pip install -r requirements_app.txt
python app.py
```

For a newly trained checkout, prepare calibration and demo database first, then build the frontend:

```bash
python calibrate_ranges.py
python init_db.py
cd frontend
npm ci
npm run build
cd ..
python app.py
```

Open http://127.0.0.1:8000/. Stop with Ctrl+C. The app binds to loopback only and is not intended as an authenticated, internet-facing service. The dashboard reads the selected local model and calibration files. It does not train on user-entered quotes. SQLite persists history locally; use `FREIGHT_DB_PATH` to configure an alternate database. For an empty history, use a new database path and initialize it. No raw shipment rows or targets are stored in the seeded SQLite database. Empirical residual ranges are not guaranteed coverage, and SHAP is additive model attribution, not causal evidence.

### Verification

```bash
python test_solution.py
python verify_outputs.py
python test_app.py
```

The optional browser smoke test requires Playwright and an installed Chromium executable:

```bash
python smoke_app_browser.py --chromium /path/to/chromium
```

### Additional offline diagnostics

```bash
python coordinate_audit.py
python error_analysis.py
python plot_comparison.py
python -m pip install -r requirements_benchmark.txt
python benchmark_models.py --threads 4
python benchmark_svr.py
python benchmark_svr_full.py
python benchmark_summary.py
```

The benchmark compares median rate-per-mile references with CatBoost, XGBoost, LightGBM, Random Forest, linear SVR and capped/full RBF SVR on the same early fold design. Capped RBF uses fewer fit rows and is ineligible for model selection; full RBF can be CPU intensive. A previous bounded full RBF run completed early folds only, and its rounded console measurements are explicitly labeled approximate. The dashboard displays available benchmark results without switching the official model. It reports unavailable summaries when none are generated.

## Source layout

- `run_assessment.py`, `freight_model.py`, `v1_reference.py` — training, feature construction and reference evaluation.
- `predict.py`, `verify_outputs.py` — checkpoint replay and output verification.
- `app.py`, `init_db.py`, `calibrate_ranges.py` — local application, database and calibration.
- `frontend/`, `web/` — React source and optional legacy static fallback.
- `benchmark_*.py`, `coordinate_audit.py`, `error_analysis.py`, `plot_comparison.py`, `eda_report.py` — offline diagnostic tools.
- `test_*.py`, `smoke_app_*.py` — verification scripts.

Development assistance was used; the candidate should review and understand the implementation and disclose assistance where required. The original assessment inputs and scorer are not modified by this solution.
