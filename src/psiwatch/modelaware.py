"""
modelaware.py — drift checks that know which kind of model you are running.

Plain drift detection asks "did the data change?". But the five classic
algorithms break in five different ways, so the useful question is
"did the data change in a way THIS model cares about?"

    family       what breaks                    extra check added by psiwatch
    -----------  -----------------------------  --------------------------------------
    linear       extrapolation off the line     share of rows outside the training range
    logistic     extrapolation + score shift    same, plus drift of the predicted
                                                probabilities / flag rate (if you pass them)
    tree         rows crossing split regions    share of rows that moved to a different
                                                value band (noise-corrected)
    svm          scale and distance to margin   std ratio (scale) + share outside range
    knn          neighbours stop being near     distance to the nearest training row
                                                vs. normal, and a scan-cost note

Rules
-----
* Additive only: these checks can RAISE a column's severity, never lower it.
  A column that the standard PSI / mean / std checks flag stays flagged.
* Pure standard library, same as the rest of psiwatch.
* Numeric columns only. Categorical and text columns keep their usual checks.
* The same per-column checks run in Guard (from the baseline fingerprint);
  the KNN neighbour-distance check needs raw baseline rows, so it runs in
  compare()/analyze() only.

    psiwatch.compare("train.csv", "new.csv", model="knn")
    psiwatch.analyze(old, new, model="logistic",
                     scores=(old_probs, new_probs), decision_threshold=0.5)

`model` is a family name ("linear", "logistic", "tree", "svm", "knn" and the
usual aliases such as "random_forest" or "svc") or a fitted estimator — its
class name is used to pick the family, nothing is imported.
"""

import math
import random

_FAMILIES = ("linear", "logistic", "tree", "svm", "knn")

_ALIASES = {
    "linear": "linear", "linearregression": "linear", "ridge": "linear",
    "lasso": "linear", "elasticnet": "linear", "sgdregressor": "linear",
    "logistic": "logistic", "logisticregression": "logistic",
    "logisticregressioncv": "logistic", "sgdclassifier": "logistic",
    "tree": "tree", "decisiontree": "tree", "decisiontreeclassifier": "tree",
    "decisiontreeregressor": "tree", "forest": "tree", "randomforest": "tree",
    "randomforestclassifier": "tree", "randomforestregressor": "tree",
    "extratrees": "tree", "extratreesclassifier": "tree",
    "gradientboosting": "tree", "gradientboostingclassifier": "tree",
    "gradientboostingregressor": "tree", "xgboost": "tree", "xgbclassifier": "tree",
    "xgbregressor": "tree", "lightgbm": "tree", "lgbmclassifier": "tree",
    "lgbmregressor": "tree",
    "svm": "svm", "svc": "svm", "svr": "svm", "linearsvc": "svm", "linearsvr": "svm",
    "nusvc": "svm",
    "knn": "knn", "kneighbors": "knn", "kneighborsclassifier": "knn",
    "kneighborsregressor": "knn", "nearestneighbors": "knn",
}

MODEL_THRESHOLDS = {
    # share of new rows outside [baseline min, baseline max]
    "range_medium": 0.05, "range_high": 0.15,
    # new std / baseline std (scale), checked in both directions
    "scale_medium": 1.5, "scale_high": 2.5,
    # noise-corrected share of rows that moved to another value band
    "region_medium": 0.10, "region_high": 0.20,
    # drift of predicted scores (PSI) and of the share flagged positive
    "score_psi_medium": 0.10, "score_psi_high": 0.25,
    "flag_rate_medium": 0.05, "flag_rate_high": 0.15,
    # KNN: median nearest-neighbour distance ratio, and share of new rows
    # farther from the training set than 95% of training rows are from each other
    "knn_ratio_medium": 1.5, "knn_ratio_high": 2.5,
    "knn_far_medium": 0.20, "knn_far_high": 0.40,
}

KNN_SCAN_NOTE_ROWS = 100_000      # above this, mention prediction-time scan cost
_KNN_BASE_CAP = 800               # sampling caps keep KNN checks fast on a phone
_KNN_NEW_CAP = 300
_KNN_SELF_CAP = 300
_KNN_MIN_BASE = 20               # below this, neighbour distances are meaningless
_KNN_MIN_NEW = 10
_RANK = {"PASS": 0, "UNKNOWN": 0, "MEDIUM": 1, "HIGH": 2}


# ─── Family resolution ────────────────────────────────────────────────────────

def resolve_family(model):
    """Map a family name or a fitted estimator to one of the five families."""
    if model is None:
        return None
    if isinstance(model, str):
        key = "".join(ch for ch in model.lower() if ch.isalnum())
    else:
        key = type(model).__name__.lower()
    fam = _ALIASES.get(key)
    if fam is None:
        fam = next((f for k, f in _ALIASES.items() if k in key and len(k) > 4), None)
    if fam is None:
        raise ValueError(
            f"Unknown model {model!r}. Use one of {list(_FAMILIES)} "
            f"(or an estimator such as LogisticRegression / RandomForestClassifier)."
        )
    return fam


# ─── Small helpers ────────────────────────────────────────────────────────────

def _sev(value, medium, high):
    return "HIGH" if value > high else "MEDIUM" if value > medium else "PASS"


def _finding(name, value, severity, reason):
    return {"check": name, "value": round(value, 4), "severity": severity, "reason": reason}


def _numeric(values):
    from .loader import cast_numeric
    return cast_numeric(values)


# ─── Per-column checks (work from a baseline summary + new values) ────────────

def _range_check(s, new, t, label):
    outside = sum(1 for v in new if v < s["min"] or v > s["max"]) / len(new)
    sev = _sev(outside, t["range_medium"], t["range_high"])
    if sev == "PASS":
        return None
    return _finding(
        "out_of_range", outside, sev,
        f"{outside * 100:.0f}% of rows fall outside the training range "
        f"[{s['min']:g}, {s['max']:g}] — {label}")


def _scale_check(s, new, t, label):
    if s["std"] <= 0 or len(new) < 2:
        return None
    mean = sum(new) / len(new)
    std = (sum((v - mean) ** 2 for v in new) / len(new)) ** 0.5
    ratio = std / s["std"]
    worst = max(ratio, 1 / ratio) if ratio > 0 else float("inf")
    sev = _sev(worst, t["scale_medium"], t["scale_high"])
    if sev == "PASS":
        return None
    return _finding(
        "scale_ratio", ratio, sev,
        f"spread changed to {ratio:.2f}x the training spread — {label}")


def _region_check(s, new, t, label):
    """Share of rows that moved to a different value band (total variation
    distance over the baseline's histogram bands), minus expected sampling noise."""
    counts = s.get("hist_counts")
    total = sum(counts or [])
    if not counts or not total or s["hist_max"] == s["hist_min"]:
        return None
    bins = len(counts)
    width = (s["hist_max"] - s["hist_min"]) / bins
    new_counts = [0] * bins
    for v in new:
        new_counts[min(max(int((v - s["hist_min"]) / width), 0), bins - 1)] += 1
    n = len(new)
    p = [c / total for c in counts]
    q = [c / n for c in new_counts]
    tvd = 0.5 * sum(abs(a - b) for a, b in zip(p, q))
    # expected TVD between two samples of the SAME distribution
    inv = 1.0 / n + 1.0 / total
    noise = 0.5 * sum(math.sqrt(2 * a * (1 - a) * inv / math.pi) for a in p)
    excess = max(tvd - noise, 0.0)
    sev = _sev(excess, t["region_medium"], t["region_high"])
    if sev == "PASS":
        return None
    return _finding(
        "region_shift", excess, sev,
        f"~{excess * 100:.0f}% of rows now land in a different value band than "
        f"in training — {label}")


_COLUMN_CHECKS = {
    "linear": [(_range_check, "a linear model extrapolates blindly off its line")],
    "logistic": [(_range_check, "the log-odds keep growing off the training range")],
    "tree": [(_region_check, "rows crossing split regions change which leaf answers")],
    "svm": [(_scale_check, "kernels and margins depend on feature scale"),
            (_range_check, "far-away points all get the same answer")],
    "knn": [(_scale_check, "distances change meaning when scale changes")],
}


def column_checks(family, summary, new_values, thresholds=None):
    """Run the family's per-column checks. `summary` is a numeric
    build_numeric_summary() dict; returns a list of findings."""
    t = {**MODEL_THRESHOLDS, **(thresholds or {})}
    new = _numeric(new_values)
    if not new or not summary or summary.get("count", 0) < 2 or len(new) < 2:
        return []
    out = []
    for fn, label in _COLUMN_CHECKS.get(family, []):
        f = fn(summary, new, t, label)
        if f:
            out.append(f)
    return out


# ─── Score drift (logistic) ───────────────────────────────────────────────────

def score_checks(old_scores, new_scores, decision_threshold=0.5, thresholds=None):
    """PSI of predicted probabilities and shift in the share flagged positive."""
    from .analyzer import _psi_numeric
    t = {**MODEL_THRESHOLDS, **(thresholds or {})}
    a, b = _numeric(old_scores), _numeric(new_scores)
    if len(a) < 2 or len(b) < 2:
        return []
    out = []
    psi = _psi_numeric(a, b)
    sev = _sev(psi, t["score_psi_medium"], t["score_psi_high"])
    if sev != "PASS":
        out.append(_finding("score_psi", psi, sev,
                            f"predicted probabilities drifted (PSI {psi}) — "
                            f"the model is answering differently"))
    r_old = sum(1 for v in a if v >= decision_threshold) / len(a)
    r_new = sum(1 for v in b if v >= decision_threshold) / len(b)
    shift = abs(r_new - r_old)
    sev = _sev(shift, t["flag_rate_medium"], t["flag_rate_high"])
    if sev != "PASS":
        out.append(_finding("flag_rate", shift, sev,
                            f"share flagged at threshold {decision_threshold:g} moved "
                            f"{r_old * 100:.0f}% → {r_new * 100:.0f}%"))
    return out


# ─── KNN neighbour distance (needs raw baseline rows) ─────────────────────────

def _standardise(rows, means, stds):
    return [[(v - m) / s for v, m, s in zip(r, means, stds)] for r in rows]


def _nn_dist(point, pool, skip_self=False):
    best = float("inf")
    for other in pool:
        if skip_self and other is point:
            continue
        d = 0.0
        for a, b in zip(point, other):
            d += (a - b) * (a - b)
            if d >= best:
                break
        else:
            best = d
    return math.sqrt(best)


def knn_checks(old_cols, new_cols, columns, thresholds=None, seed=0):
    """
    Distance from each new row to its nearest training row, compared with how
    far training rows normally are from each other. Needs raw rows.
    Returns (findings, notes).
    """
    t = {**MODEL_THRESHOLDS, **(thresholds or {})}
    cols = [c for c in columns if c in old_cols and c in new_cols]
    notes = []
    base_n = len(next(iter(old_cols.values()))) if old_cols else 0
    if base_n > KNN_SCAN_NOTE_ROWS:
        notes.append(
            f"KNN never builds a model: every prediction re-scans all {base_n:,} "
            f"training rows. Consider an index (KD-tree / ANN) or fewer rows.")

    # keep only rows where every chosen column is numeric
    def to_rows(data):
        n = min(len(data[c]) for c in cols)
        rows = []
        for i in range(n):
            row = []
            for c in cols:
                try:
                    v = float(data[c][i])
                except (TypeError, ValueError):
                    row = None
                    break
                if v != v:
                    row = None
                    break
                row.append(v)
            if row is not None:
                rows.append(row)
        return rows

    if len(cols) < 1:
        notes.append("KNN neighbour-distance check skipped: no numeric columns "
                     "to measure distance on.")
        return [], notes
    base, new = to_rows(old_cols), to_rows(new_cols)
    if len(base) < _KNN_MIN_BASE or len(new) < _KNN_MIN_NEW:
        notes.append(
            f"KNN neighbour-distance check skipped: it needs at least "
            f"{_KNN_MIN_BASE} baseline and {_KNN_MIN_NEW} new rows that are numeric in "
            f"every numeric column (found {len(base)} and {len(new)}). "
            f"The per-column scale check still ran.")
        return [], notes

    rnd = random.Random(seed)
    base_s = rnd.sample(base, min(len(base), _KNN_BASE_CAP))
    new_s = rnd.sample(new, min(len(new), _KNN_NEW_CAP))
    k = len(cols)
    means = [sum(r[i] for r in base_s) / len(base_s) for i in range(k)]
    stds = [max((sum((r[i] - means[i]) ** 2 for r in base_s) / len(base_s)) ** 0.5, 1e-9)
            for i in range(k)]
    base_z = _standardise(base_s, means, stds)
    new_z = _standardise(new_s, means, stds)

    self_pts = rnd.sample(base_z, min(len(base_z), _KNN_SELF_CAP))
    base_d = sorted(_nn_dist(p, base_z, skip_self=True) for p in self_pts)
    new_d = sorted(_nn_dist(p, base_z) for p in new_z)

    med_base = base_d[len(base_d) // 2]
    med_new = new_d[len(new_d) // 2]
    ratio = med_new / med_base if med_base > 0 else (1.0 if med_new == 0 else float("inf"))
    p95 = base_d[min(int(0.95 * len(base_d)), len(base_d) - 1)]
    far = sum(1 for d in new_d if d > p95) / len(new_d)

    out = []
    sev = _sev(ratio, t["knn_ratio_medium"], t["knn_ratio_high"])
    if sev != "PASS":
        out.append(_finding(
            "neighbour_distance", ratio, sev,
            f"new rows sit {ratio:.1f}x farther from their nearest training row "
            f"than training rows do from each other — neighbours are less relevant"))
    # 5% of healthy rows exceed the 95th percentile by construction
    sev = _sev(far, t["knn_far_medium"], t["knn_far_high"])
    if sev != "PASS":
        out.append(_finding(
            "far_from_training", far, sev,
            f"{far * 100:.0f}% of new rows are farther from the training set than "
            f"95% of training rows are from each other (expected ~5%)"))
    return out, notes


# ─── Apply to an analyze() result ─────────────────────────────────────────────

def _apply_to_column(col_result, findings, family):
    col_result.setdefault("model_checks", []).extend(findings)
    for f in findings:
        col_result.setdefault("reasons", []).append(f"[{family}] {f['reason']}")
        if _RANK[f["severity"]] > _RANK.get(col_result["severity"], 0):
            col_result["severity"] = f["severity"]


def _finish(result, family, dataset_findings, notes):
    from .analyzer import summarize_results
    health, summary = summarize_results(result["columns"])
    result["health_score"], result["summary"] = health, summary
    result["model"] = {"family": family, "findings": dataset_findings, "notes": notes}
    return result


def apply_model_checks(result, family, new_cols, summaries=None, old_cols=None,
                       scores=None, decision_threshold=0.5, thresholds=None):
    """
    Add the family's checks to an analyze() result, in place, and re-score it.

    summaries: {column: {"type": "numeric", "summary": ...}} (a lock/baseline);
        when absent, summaries are built from `old_cols`.
    old_cols:  raw baseline columns — needed for KNN neighbour distances.
    scores:    (old_scores, new_scores) predicted probabilities, logistic only.
    """
    from .analyzer import build_numeric_summary
    family = resolve_family(family)
    dataset_findings, notes = [], []

    for col, res in result["columns"].items():
        if res.get("type") != "numeric":
            continue
        if summaries and col in summaries:
            entry = summaries[col]
            if entry["type"] != "numeric":
                continue
            s = entry["summary"]
        elif old_cols and col in old_cols:
            s = build_numeric_summary(_numeric(old_cols[col]))
        else:
            continue
        found = column_checks(family, s, new_cols.get(col, []), thresholds)
        if found:
            _apply_to_column(res, found, family)

    if family == "logistic" and scores is not None:
        old_s, new_s = scores
        dataset_findings += score_checks(old_s, new_s, decision_threshold, thresholds)
    elif scores is not None:
        notes.append("scores= is only used with model='logistic' and was ignored.")

    if family == "knn":
        if old_cols:
            numeric = [c for c, r in result["columns"].items() if r.get("type") == "numeric"]
            f, n = knn_checks(old_cols, new_cols, numeric, thresholds)
            dataset_findings += f
            notes += n
        else:
            notes.append("KNN neighbour-distance check needs raw baseline rows; "
                         "skipped (scale checks still ran).")

    if notes:
        result["warnings"] = list(result.get("warnings", [])) + [
            f"[{family}] {n}" for n in notes]

    if dataset_findings:
        worst = max(dataset_findings, key=lambda f: _RANK[f["severity"]])
        # a dataset-level model finding can't be pinned to one column, so it
        # lowers the health score directly instead of inventing a column.
        penalty = {"MEDIUM": 15, "HIGH": 35}.get(worst["severity"], 0)
        _finish(result, family, dataset_findings, notes)
        result["health_score"] = max(0, result["health_score"] - penalty)
        if worst["severity"] == "HIGH":
            result["health_score"] = min(result["health_score"], 50)
        result["warnings"] = list(result.get("warnings", [])) + [
            f"[{family}] {f['reason']}" for f in dataset_findings]
    else:
        _finish(result, family, dataset_findings, notes)
    return result
