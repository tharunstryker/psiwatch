"""
test_modelaware.py — model-aware drift checks (linear / logistic / tree / svm / knn).
"""

import random

import pytest

import psiwatch
from psiwatch import Guard
from psiwatch.modelaware import resolve_family

SEV = {"PASS": 0, "UNKNOWN": 0, "MEDIUM": 1, "HIGH": 2}


def _uniform(n, lo, hi, seed):
    r = random.Random(seed)
    return [r.uniform(lo, hi) for _ in range(n)]


def _gauss(n, mu, sd, seed):
    r = random.Random(seed)
    return [r.gauss(mu, sd) for _ in range(n)]


def _checks(result, col="x"):
    return [c["check"] for c in result["columns"][col].get("model_checks", [])]


# ─── family resolution ────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,family", [
    ("linear", "linear"), ("Ridge", "linear"), ("logistic_regression", "logistic"),
    ("random_forest", "tree"), ("DecisionTree", "tree"), ("SVC", "svm"),
    ("knn", "knn"), ("KNeighborsClassifier", "knn"),
])
def test_resolve_names(name, family):
    assert resolve_family(name) == family


def test_resolve_estimator_by_class_name():
    class RandomForestClassifier:  # no sklearn needed
        pass
    assert resolve_family(RandomForestClassifier()) == "tree"


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        resolve_family("transformer-9000")
    assert resolve_family(None) is None


# ─── per-algorithm detection ──────────────────────────────────────────────────

def test_linear_flags_extrapolation():
    old = {"x": _uniform(500, 1, 20, 1)}
    new = {"x": _uniform(300, 40, 80, 2)}
    r = psiwatch.analyze(old, new, model="linear")
    assert "out_of_range" in _checks(r)
    assert r["columns"]["x"]["severity"] == "HIGH"
    assert any("[linear]" in why for why in r["columns"]["x"]["reasons"])
    assert r["model"]["family"] == "linear"


def test_svm_flags_scale_change_even_when_mean_is_stable():
    old = {"x": _gauss(600, 0, 1, 3)}
    new = {"x": _gauss(400, 0, 3, 4)}
    r = psiwatch.analyze(old, new, model="svm")
    assert "scale_ratio" in _checks(r)


def test_tree_flags_rows_crossing_bands():
    old = {"x": _uniform(600, 0, 100, 5)}
    new = {"x": _uniform(400, 40, 100, 6)}      # 40% of the old mass is gone
    r = psiwatch.analyze(old, new, model="tree")
    assert "region_shift" in _checks(r)


def test_logistic_flags_score_drift_and_flag_rate():
    old = {"x": _gauss(500, 0, 1, 7)}
    new = {"x": _gauss(300, 0, 1, 8)}
    healthy = _uniform(500, 0, 0.6, 9)
    shifted = _uniform(300, 0.4, 1.0, 10)
    r = psiwatch.analyze(old, new, model="logistic", scores=(healthy, shifted))
    names = [f["check"] for f in r["model"]["findings"]]
    assert "score_psi" in names and "flag_rate" in names
    assert r["health_score"] <= 50
    assert any("[logistic]" in w for w in r["warnings"])


def test_logistic_same_scores_no_findings():
    old = {"x": _gauss(500, 0, 1, 7)}
    new = {"x": _gauss(300, 0, 1, 8)}
    a, b = _uniform(500, 0, 1, 11), _uniform(300, 0, 1, 12)
    r = psiwatch.analyze(old, new, model="logistic", scores=(a, b))
    assert r["model"]["findings"] == []


def test_knn_catches_what_per_column_checks_miss():
    """Two clusters at (0,0) and (10,10); new rows at (0,10) and (10,0) have
    IDENTICAL per-column distributions but sit far from every training row."""
    r = random.Random(13)
    old = {"a": [], "b": []}
    for i in range(400):
        c = 0 if i % 2 == 0 else 10
        old["a"].append(c + r.gauss(0, 0.5))
        old["b"].append(c + r.gauss(0, 0.5))
    new = {"a": [], "b": []}
    for i in range(300):
        new["a"].append((0 if i % 2 == 0 else 10) + r.gauss(0, 0.5))
        new["b"].append((10 if i % 2 == 0 else 0) + r.gauss(0, 0.5))

    plain = psiwatch.analyze(old, new)
    assert plain["summary"]["high_count"] == 0           # standard checks see nothing

    r2 = psiwatch.analyze(old, new, model="knn")
    names = [f["check"] for f in r2["model"]["findings"]]
    assert "neighbour_distance" in names
    assert r2["health_score"] < plain["health_score"]
    assert r2["health_score"] <= 50


def test_knn_scan_cost_note():
    from psiwatch.modelaware import knn_checks
    big = {"a": list(range(100_001))}
    _, notes = knn_checks(big, {"a": [1.0] * 50}, ["a"])
    assert any("100,001" in n for n in notes)


# ─── safety properties ────────────────────────────────────────────────────────

@pytest.mark.parametrize("family", ["linear", "logistic", "tree", "svm", "knn"])
def test_healthy_data_has_no_model_findings(family):
    for seed in range(15):
        old = {"x": _gauss(500, 50, 10, seed), "y": _uniform(500, 0, 5, seed + 100)}
        new = {"x": _gauss(250, 50, 10, seed + 200), "y": _uniform(250, 0, 5, seed + 300)}
        r = psiwatch.analyze(old, new, model=family)
        assert r["model"]["findings"] == [], (family, seed)
        for col in r["columns"].values():
            assert not col.get("model_checks"), (family, seed, col)


@pytest.mark.parametrize("family", ["linear", "tree", "svm", "knn"])
def test_never_lowers_severity(family):
    old = {"x": _gauss(500, 0, 1, 21)}
    new = {"x": _gauss(300, 0.9, 1.4, 22)}
    plain = psiwatch.analyze(old, new)
    aware = psiwatch.analyze(old, new, model=family)
    assert SEV[aware["columns"]["x"]["severity"]] >= SEV[plain["columns"]["x"]["severity"]]
    assert aware["health_score"] <= plain["health_score"]


def test_without_model_result_is_unchanged():
    old = {"x": _gauss(300, 0, 1, 31)}
    new = {"x": _gauss(300, 0, 1, 32)}
    assert "model" not in psiwatch.analyze(old, new)


def test_categorical_columns_untouched():
    old = {"plan": ["a", "b"] * 100, "x": _gauss(200, 0, 1, 33)}
    new = {"plan": ["a", "b"] * 100, "x": _gauss(200, 0, 1, 34)}
    r = psiwatch.analyze(old, new, model="linear")
    assert "model_checks" not in r["columns"]["plan"]


def test_compare_accepts_model(capsys):
    old = {"x": _uniform(400, 1, 20, 41)}
    new = {"x": _uniform(300, 40, 80, 42)}
    r = psiwatch.compare(old, new, model="linear")
    assert r["columns"]["x"]["severity"] == "HIGH"
    with pytest.raises(psiwatch.DriftDetected):
        psiwatch.compare(old, new, model="linear", fail_on_drift=True)


# ─── Guard ────────────────────────────────────────────────────────────────────

def test_guard_with_model_flags_extrapolation():
    train = {"x": _uniform(1000, 1, 20, 51)}
    lock = psiwatch.save_baseline  # noqa: F841  (API presence)
    from psiwatch.locker import save_lock, read_lock
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "b.json")
        save_lock(train, lock_path=path, quiet=True)
        g = Guard(read_lock(path), min_samples=50, check_every=50,
                  background=False, model="linear", cooldown=0)
        rows = [{"x": v} for v in _uniform(200, 40, 80, 52)]
        g.observe(rows)
        g.check()
        names = [c["check"] for c in g.last_result["columns"]["x"]["model_checks"]]
        assert "out_of_range" in names


def test_guard_healthy_traffic_stays_quiet_with_model():
    from psiwatch.locker import save_lock, read_lock
    import tempfile, os
    for family in ("linear", "tree", "svm", "knn"):
        train = {"x": _gauss(1000, 50, 10, 61)}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "b.json")
            save_lock(train, lock_path=path, quiet=True)
            for seed in range(10):
                g = Guard(read_lock(path), min_samples=100, check_every=100,
                          background=False, model=family)
                g.observe([{"x": v} for v in _gauss(150, 50, 10, 70 + seed)])
                g.check()
                assert g.alerts == 0, (family, seed)


# ─── skipped checks are reported (0.16.3) ─────────────────────────────────────

def test_knn_small_data_says_it_skipped():
    old = {"x": [1.0, 2.0, 3.0, 4.0, 5.0] * 2}      # 10 rows: below the minimum
    new = {"x": [1.0, 2.0, 3.0, 4.0, 5.0] * 2}
    r = psiwatch.analyze(old, new, model="knn")
    assert any("neighbour-distance check skipped" in w and "(found 10 and 10)" in w
               for w in r["warnings"])
    assert r["model"]["findings"] == []


def test_knn_without_numeric_columns_says_it_skipped():
    old = {"plan": ["a", "b"] * 50}
    new = {"plan": ["a", "b"] * 50}
    r = psiwatch.analyze(old, new, model="knn")
    assert any("no numeric columns" in w for w in r["warnings"])


def test_knn_with_enough_data_does_not_warn_about_skipping():
    old = {"x": _gauss(200, 0, 1, 81)}
    new = {"x": _gauss(100, 0, 1, 82)}
    r = psiwatch.analyze(old, new, model="knn")
    assert not any("skipped" in w for w in r["warnings"])
