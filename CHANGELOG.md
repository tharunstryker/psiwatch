# Changelog

All notable changes to psiwatch, newest first. Installed psiwatch shows the highlights of your version with `psiwatch version`.

## v0.16.5
- **Release process:** PyPI releases are now published by GitHub Actions when a GitHub Release is created (`.github/workflows/publish.yml`): tests on Python 3.8-3.13, build, tag/version check, then upload with PyPI Trusted Publishing, so no API token is needed. No functional changes to the library. The CI and publish test jobs are pinned to `ubuntu-22.04` because `ubuntu-latest` (now Ubuntu 26.04) has no prebuilt Python 3.8/3.9 for `actions/setup-python`.

## v0.16.4
- **Housekeeping:** the author and license name is now **Kairo** (package metadata, `LICENSE`, README, DEVLOG). No functional changes.

## v0.16.3
- **Fixed: `model="knn"` skipped its neighbour-distance check silently on small data.** The check needs at least 20 baseline and 10 new rows that are numeric in every numeric column; with fewer (or no numeric columns) it did nothing and the report gave no hint, so a short file looked like "KNN checked, nothing found". The report now says it was skipped and why.
- **Changed:** notes from the model-aware checks (a skipped check, `scores=` ignored for a non-logistic model, the large-training-set scan-cost note for KNN) are now added to the result's `warnings`, so they show in terminal, HTML and JSON reports. They were previously only in `result["model"]["notes"]`.
- Tests: +3.

## v0.16.2
- **Added: model-aware drift checks.** Different models break in different ways, so `compare()`, `analyze()`, `compare_data()` and `Guard` take `model=` (`"linear"`, `"logistic"`, `"tree"`, `"svm"`, `"knn"`, common aliases such as `"random_forest"` or `"svc"`, or a fitted estimator whose class name picks the family; nothing is imported). New module `psiwatch.modelaware`.
  - **linear / logistic:** share of new rows outside the training range (extrapolation). Logistic can also check predicted probabilities with `scores=(old_scores, new_scores)` and `decision_threshold=`: PSI of the scores and the shift in the share flagged positive.
  - **tree:** share of rows that moved to a different value band (total variation distance over the baseline's 10 histogram bands, minus the expected sampling noise).
  - **svm:** spread ratio (new std / baseline std, either direction) and out-of-range share.
  - **knn:** distance from each new row to its nearest training row compared with how far training rows are from each other (standardised, sampled so it stays fast), plus a note when every prediction would re-scan more than 100,000 training rows. This catches new *combinations* of familiar values that per-column checks cannot see (see `docs/examples/model_aware.py`: plain check 100/100, knn 50/100).
- The checks only ever **raise** a column's severity (reasons are tagged like `[linear] ...`), never lower it, and the health score is recomputed. Dataset-level findings (logistic scores, knn distance) lower the health score directly and appear in `result["model"]["findings"]` and the warnings. Numeric columns only; categorical and text columns are unchanged.
- **Guard:** `Guard(..., model="svm")` runs the per-column checks from the baseline fingerprint. KNN's neighbour-distance check needs raw rows, so a Guard runs only its scale check.
- **CLI:** `psiwatch compare old.csv new.csv --algo knn` (also `summary`). Named `--algo` because `--model` already means the model file in `lock` / `check`. Ignored with `--thresholds-file`.
- Healthy data stays quiet: property tests run 15 seeds per family with no findings, and Guard traffic stays at zero alerts.
- Tests: +31 in `tests/test_modelaware.py`. Docs: README "Model-aware drift" section and `docs/examples/model_aware.py`.

## v0.16.1
- **Fixed: constant baseline columns were invisible to a Guard or lock.** When a baseline column never varied (always `0`, always one value), mean/std shift are undefined and a locked baseline's histogram has no width, so a Guard or `psiwatch check` reported no drift even when every new value was `1,000,000`. `analyze_numeric` now measures the share of new values that differ from the constant: above 5% is MEDIUM, above 20% is HIGH (thresholds `constant_change_medium` / `constant_change_high`). The result carries `baseline_constant` and `constant_changed_share` in its metrics.
- **Fixed: chi-square exploded when a new category appeared.** Categories absent from the baseline had a 1e-6 expected share, so one new category at 18% produced a chi-square around 41,000. Unseen categories are now left out of the statistic; they are still reported as "New categories found" and through PSI.
- **Fixed: `compare --thresholds-file`.** The health score is now computed exactly as in a normal compare (a HIGH column caps it at 50; before, one HIGH column in 20 scored 95), `--text-columns` / `--no-text-detect` are honoured (`compare_with_learned_thresholds(text_columns=..., detect_text=...)`), and `--output report.html` / `.txt` writes a real report instead of JSON.
- **Fixed: HTML report title.** It read `DRIFTWATCH REPORT`; it now reads `PSIWATCH REPORT`.
- **Changed: rising/falling words.** A word is only listed as rising or falling when its share of documents moved by at least one percentage point (so 20.2% to 20.8% is no longer listed).
- **Added: `psiwatch.assert_no_drift(old, new, min_health=80, max_severity="PASS")`** for pytest / unittest. Raises `AssertionError` naming every drifted column and why. Also `psiwatch.testing`.
- **Docs:** the README example output is now real output; the trend-direction note no longer claims arrows are printed (it is in `result` as `"up"`/`"down"`/`"stable"`); a Guard snippet moved near the top; the Guard section explains that alerts need `logging.basicConfig(...)`; Parquet/DataFrame inputs are marked as needing pandas. New runnable example: `docs/examples/flask-example` (joblib + Flask + Guard).
- Tests: 164 (149 + 15 new).

## v0.16.0
- **Added: model-attached baselines.** `psiwatch.save_baseline(X_train, "model.joblib")` writes a bounded fingerprint of the training data to `model.joblib.psiwatch.json` (summary statistics only, never raw rows) and records the model file's SHA-256. `load_baseline()`, `verify_baseline()` and `baseline_path()` complete the API. If the model file changes (you retrained it), `Guard.from_model()` and `psiwatch check --model` warn that the baseline is stale. Accepts DataFrames, dicts, lists of dicts, CSV paths, and numpy/list arrays with `feature_names`.
- **Added: `psiwatch.Guard` — a drift guard for deployed models.** Keeps a rolling window of live inputs, compares it to the baseline, and alerts through the log, a Slack/Discord/generic webhook, and/or an `on_drift(result)` callback, with a cooldown (a recovery resets it so a new incident alerts immediately). `@guard.watch` decorates any Flask / FastAPI / plain function, sync or async; `guard.observe()`, `check()`, `status()`, `reset()` and `wait()` for direct use. Options: `window`, `min_samples`, `check_every`, `alert_on` (`"HIGH"`/`"MEDIUM"`), `thresholds`, `webhook`, `on_drift`, `cooldown`, `sample`, `background`, `columns`, `ignore_columns`, `features`.
  - Checks and alerts run in a background thread by default, so serving never waits on monitoring. Thread-safe. `@guard.watch` logs and swallows its own errors, so a prediction is never lost because of psiwatch. None/NaN values are treated as missing.
  - **Small-window noise correction.** PSI on healthy 200-row windows exceeds the usual HIGH line (0.25) about 1 time in 100 and the MEDIUM line (0.1) about 1 time in 4. The Guard widens each column's PSI / mean-shift / std-shift / category-share thresholds by the noise expected for its window size (text columns already had their own correction). In simulation: about 0.6% of healthy runs raise a HIGH alert (1 in 180), a +1 standard-deviation shift or a changed category mix is caught 100% of the time, and a +0.5 sd shift reaches MEDIUM almost always (use `alert_on="MEDIUM"` to be told).
- **Added (CLI):** `psiwatch lock train.csv --model model.joblib`, `psiwatch check new.csv --model model.joblib`, `psiwatch lock-info --model model.joblib`.
- **Added (API):** `analyze(column_thresholds={column: {...}})` for per-column threshold overrides; `locker.read_lock()`; `save_lock(meta=..., quiet=True)`.
- **Added:** `docs/examples/model_guard.py` — a standard-library-only demo of the whole loop.
- Limits worth knowing: each worker process has its own window and alerts (a multi-worker Gunicorn deployment alerts once per worker — use the webhook's own dedupe or `cooldown`); the Guard watches *inputs*, not model outputs or accuracy.
- Tests: 149 (99 + 50 new, including property tests that healthy windows stay quiet and a 1-sd shift is still caught). Verified end to end with real joblib, scikit-learn, Flask and FastAPI.

## v0.15.1
- **Added:** `psiwatch version` now also prints the highlights of the installed release and a link to the full changelog. `psiwatch version --short` prints only the number, for scripts.
- **Docs:** README restructured — Install and Quickstart come first (`pip install psiwatch`), sections are grouped (Usage, Text Drift, Understanding the Report, Monitoring, Configuration, Development), and the hard-coded version line was removed. Release history now lives in this file.
- **Project:** GitHub Actions CI added to the repository (pytest on Python 3.8–3.13, package build, version-consistency and zero-dependency checks).
- Tests: 99 (+6 checks that every release has notes in `whatsnew.py` and `CHANGELOG.md`).

## v0.15.0
- **Added:** free-text column drift. Columns of sentences (chat messages, reviews, tickets, queries) are auto-detected and analysed for vocabulary drift (noise-corrected Jensen-Shannon divergence), rising/falling/brand-new words, unseen-word rate (Good-Turing corrected), script/language mix, length, and structure (empty, duplicate, URL, digit, upper-case, symbol rates). Pure Python, zero dependencies, no models. Works in `compare`, `analyze`, `summary`, `lock`/`check`, `trend`, `--plot` and `--embed-chart`.
  - `--text-columns a,b` / `text_columns=[...]` forces text analysis; `--no-text-detect` / `detect_text=False` restores pre-0.15 behaviour (text treated as categorical).
  - New thresholds: `text_jsd_medium/high`, `text_oov_medium/high`, `text_script_shift_medium/high`, `text_structure_shift`. New config keys: `text_columns`, `detect_text`.
  - Behaviour change: a free-text column that used to be reported as `[categorical]` is now reported as `[text]`.
  - Lock files gain a `text` column type (bounded: top-1,000 word counts + scalars). Locks containing text columns cannot be read by psiwatch < 0.15.
- **Fixed (README):** removed the non-existent `--config` flag; replaced the competitor comparison (unverified "No" claims and wrong sizes) with dependency counts and wheel sizes measured from PyPI metadata; corrected the package size (~74 KB wheel, not ~15 KB); replaced stale hand-rolled test output with the real pytest summary.
- Tests: 93 (53 existing + 40 new, including noise-calibration tests that require healthy data to stay PASS, and checks that every release has notes).

## v0.14.0
- **Added:** `psiwatch.viz.plot_drift()` — real baseline-vs-new histogram overlay charts (numeric columns) and category frequency comparisons (categorical columns), saved as a PNG/PDF/SVG. Built from the exact same binned histogram data PSI itself uses — not an approximation from summary stats.
  - `psiwatch compare old.csv new.csv --plot drift.png`
  - `psiwatch compare old.csv new.csv --plot drift.png --plot-style seaborn-v0_8-darkgrid`
  - Python: `from psiwatch.viz import plot_drift; plot_drift("old.csv", "new.csv", output="drift.png")`
  - Customization: `title=` and `dpi=` params (`plot_drift(..., title="Q3 Sales Drift", dpi=200)`) for presentation-ready output.
  - **Requires `matplotlib`** — install with `pip install psiwatch[charts]` or `pip install matplotlib`. This is the one deliberate exception to psiwatch's zero-dependency core: matplotlib is imported lazily *inside* `plot_drift()`/`plot_drift_bytes()` only, never at module load, so `import psiwatch` and every other feature remain fully dependency-free regardless of whether matplotlib is installed.
  - **No seaborn dependency, by design:** modern matplotlib ships several seaborn-derived style sheets built in (`seaborn-v0_8`, `seaborn-v0_8-darkgrid`, etc. — see `--plot-style`), so you get seaborn's visual look without psiwatch importing seaborn itself. If you want actual seaborn-specific plot types for your own custom analysis, install seaborn yourself and work with psiwatch's result data directly — psiwatch doesn't broker that.
- **Added:** `--embed-chart` — embeds the drift chart directly into an HTML report as an inline base64 image, instead of a separate chart file to keep track of alongside the report.
  - `psiwatch compare old.csv new.csv --output report.html --embed-chart`
  - Python: `psiwatch.compare(old, new, output="report.html", embed_chart=True)`
  - Silently ignored (no error) if `--output` isn't `.html`, or if no `--output` is given at all — only raises if you actually requested embedding and matplotlib is missing.
  - Uses a new `psiwatch.viz.plot_drift_bytes()` that returns PNG bytes in memory rather than writing a file, sharing the same chart-building logic as `plot_drift()` (no duplicated drawing code between the file and embedded paths).

## v0.13.0
- **Added:** `psiwatch learn-thresholds` — learns a per-column PSI threshold from a sequence of historical "normal" snapshots, instead of using one fixed global threshold for every column. Columns with naturally higher variance get a more lenient learned threshold; naturally stable columns keep a tight one. Uses `mean + sensitivity*std` over historical PSI (default sensitivity 3.0), clamped between 0.125 and 0.75 so it can never become dangerously lenient or impractically strict. Saves to a JSON file (default `psiwatch_thresholds.json`).
  - `psiwatch learn-thresholds day1.csv day2.csv ... --output thresholds.json`
  - `psiwatch learn-thresholds --dir history/ --output thresholds.json`
  - `psiwatch compare new_base.csv new_data.csv --thresholds-file thresholds.json`
  - **Scope note:** only the PSI threshold is learned/adapted. `mean_shift_high`/`std_shift_high` and other checks still use the global default — severity is the worst of all checks combined, so a column can still be flagged HIGH via a real mean/std shift even when its learned PSI threshold says PSI itself is within normal historical range.
  - **Data size note:** PSI is sensitive to sample size — snapshots under ~500 rows can produce learned thresholds that don't make intuitive sense (a tightly-distributed column can appear noisier than a widely-distributed one purely from bin-edge sensitivity at low N). `learn-thresholds` warns when any snapshot is under 500 rows.
- **Added:** runnable Java and JavaScript examples (`docs/examples/`) showing how to call the `psiwatch` CLI as a subprocess and parse its JSON report — no psiwatch code changes needed, since this already worked for any language capable of running a subprocess and parsing JSON. See `docs/java-interop.md`.

## v0.12.2
- **Added:** Parquet file support — `compare()`, `analyze()`, and the CLI `compare` command now accept `.parquet`/`.pq` file paths anywhere a CSV path is accepted, auto-detected by extension. Requires `pandas` + `pyarrow` to be installed (optional — psiwatch's core stays zero-dependency).
- **Added:** `load_sql(query, connection)` in `psiwatch.loader` — run a SQL query against any DB-API connection you already have open (`sqlite3`, `psycopg2`, `pymysql`, SQLAlchemy, etc.) and feed the result straight into `compare_data()`. psiwatch does not bundle or require any DB driver — bring your own connection.
- **Fixed:** values like `"NaN"`, `"inf"`, `"-Infinity"` were silently accepted by `float()` and could crash `compare()`/`analyze()` downstream during PSI binning. `cast_numeric()` now explicitly rejects NaN/infinity, treating them the same as any other unparseable value.
- **Fixed:** numeric columns with non-numeric/garbage values (including the NaN/inf case above) were silently dropped with no indication anywhere in the report — `new_count` would just be smaller than expected. A warning now reports exactly how many values (and what %) were excluded, on both the baseline and new side.

## v0.12.1
- **Fixed:** package metadata in `pyproject.toml` — corrected author name/email and switched `license` to the SPDX-string format expected by current packaging tooling. No code changes.

## v0.12.0 — security & bug-fix release (no new features)
- **Fixed:** `psiwatch lock` was storing the entire raw baseline dataset inside the lock file (under `values_sample`) instead of a statistical fingerprint — a 10,000-row baseline produced a multi-MB lock file containing your original training data. Lock files now store mean/std/percentiles plus a 10-bin histogram (numeric) or category frequencies (categorical) — bounded size regardless of dataset size, and no raw rows. Lock files created before this fix are detected and rejected with a message to re-run `psiwatch lock`.
- **Fixed:** HTML reports (`to_html()`, `to_html_trend()`) interpolated column names, category values, and source filenames directly into the page — and into an inline `<script>` block for the trend chart — with no escaping. A column name or category value containing `<script>...</script>` would execute when the report was opened in a browser. All interpolated content is now HTML-escaped, with an additional guard against `</script>` breakout in the chart's JSON payload.
- **Fixed:** `import psiwatch` made a network call to PyPI on every import (the update-check banner), even inside training pipelines, notebooks, or CI steps that never touch the CLI. The check now only runs from the `psiwatch` CLI itself; plain `import psiwatch` makes zero network calls. `compare()`'s `silent_update` parameter is now a documented no-op (kept so existing calls don't break) since the check it used to suppress no longer happens at that call site.
- Test suite converted from a standalone script with a hand-rolled pass/fail counter (no real `assert`s, never run by CI) into a real `pytest` suite across 6 files, including dedicated regression tests for all three fixes above. Added `.github/workflows/ci.yml` running the suite on Python 3.8–3.13 plus a package-build and version-consistency check on every push and pull request.

## v0.11.0
- `psiwatch trend` — track drift across a sequence of datasets over time; detect worsening columns
- `psiwatch watch` — poll a directory for new CSV files and check each against a lock baseline; persists seen-file state across `--once` runs (cron/CI-safe)
- `--webhook URL` — send Slack, Discord, or generic JSON alert on any drift detection (`compare`, `check`, `summary`, `watch`)
- Config file support — drop a `psiwatch.toml` or `.psiwatchrc` (JSON) in your project directory to set default thresholds, columns, webhook, etc.; CLI flags always override
- `analyze_trend()` Python API — full programmatic access to trend result dict including `worsening_columns` and `column_history`
- `watch_directory()` Python API — embed directory watching in your own scripts
- `send_webhook()` Python API — post drift alerts to any endpoint from Python
- `load_config()` Python API — load and apply config files programmatically
- Webhook skips automatically when health score ≥ 80 (drift-only alerting by default)
- `--once` flag on `watch` — single-pass mode for cron jobs and CI pipelines

## v0.10.1
- `result["summary"]` in `analyze()` — `high_count`, `medium_count`, `pass_count`, `drifted_columns`, `stable_columns`, `total_columns`
- Sample size warning — fires when baseline and new data differ by more than 10x (PSI unreliable at extreme size ratios)
- `--ignore-columns / -x` flag — skip columns by name (IDs, timestamps, row numbers)
- `psiwatch summary` command — one-line health score for shell scripts without a full report
- `psiwatch lock` / `check` / `lock-info` — baseline locking: save a statistical fingerprint of training data, ship it with your model, check against it in CI without the original CSV

## v0.10.0
- `psiwatch update` CLI command — self-upgrade without leaving the terminal
- Trend direction (↑ ↓ →) — numeric columns now show which way the mean moved
- Vanished category detection — categories missing from new data flagged explicitly
- Version banner fixed — fixed-width box, never misaligns on any version string length
- CI detection — banner auto-suppressed when `CI=true` or `GITHUB_ACTIONS=true`
- `--silent` CLI flag — suppress update banner in scripts
- `silent_update` param in `compare()` — same for programmatic use
- JSON output now includes `source_info` field
- `pyproject.toml` classifiers expanded — Python 3.8–3.13, better discoverability
- `vanished_categories` in all output formats (terminal, HTML, TXT, JSON)

## v0.9.0 (previous)
- pandas DataFrame support — pass DataFrames directly to `compare()`
- List of dicts input — `[{"age": 22, "city": "Chennai"}, ...]` supported
- `--fail-on-drift` CLI flag — exit code 1 when drift detected, for CI/CD pipelines
- `DriftDetected` exception — catch in Python for custom alerting logic
- Auto version check against PyPI, 24h cached
- Health score hard-cap — any HIGH column caps score at ≤50
- Missing column warnings — schema mismatches shown explicitly
- Mixed-type column warnings — columns 50-80% numeric now warn
- Timestamp + source in all reports
- Chi-square O(n²) → O(n)

## v0.2.0
- Custom threshold configuration (`psi_threshold`, `thresholds` dict)
- Column filtering (`columns` parameter)
- HTML report output
- `analyze()` function for programmatic access

## v0.1.0
- Initial release
- CSV comparison via CLI and Python API
- PSI, Mean Shift, Std Shift, Chi-Square, New Category detection
- Terminal, JSON, TXT output
- Zero dependencies
