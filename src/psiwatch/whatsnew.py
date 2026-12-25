"""
whatsnew.py — release highlights shown by `psiwatch version`.

NOTES holds short highlights for recent releases so they ship inside the
installed package (CHANGELOG.md is not installed by pip). The full history
lives in CHANGELOG.md. When you cut a release, add its entry to BOTH — a
test fails if the current version is missing from either.
"""

CHANGELOG_URL = "https://github.com/tharunstryker/psiwatch/blob/main/CHANGELOG.md"

NOTES = {
    "0.16.5": {
        "title": "Releases publish from GitHub",
        "items": [
            "PyPI releases are now built and published by GitHub Actions (Trusted Publishing).",
            "No functional changes.",
        ],
    },
    "0.16.4": {
        "title": "Author name updated",
        "items": [
            "Author and license name is now Kairo (package metadata, LICENSE, README).",
            "No functional changes.",
        ],
    },
    "0.16.3": {
        "title": "Model-aware checks say when they skip",
        "items": [
            "model='knn' now tells you in the report when the neighbour-distance check "
            "is skipped (it needs at least 20 baseline and 10 new numeric rows) instead of "
            "staying silent.",
            "Model-aware notes (skipped checks, ignored scores=, large KNN training sets) "
            "now appear in the report's warnings.",
        ],
    },
    "0.16.2": {
        "title": "Model-aware drift checks",
        "items": [
            "compare/analyze/Guard accept model='linear' | 'logistic' | 'tree' | 'svm' | 'knn' "
            "(or a fitted estimator) and add the checks that kind of model is sensitive to.",
            "linear/logistic flag rows outside the training range; logistic can also watch "
            "predicted-probability drift with scores=(old, new).",
            "tree flags rows crossing value bands; svm flags scale changes; knn flags new rows "
            "that sit far from every training row.",
            "CLI: psiwatch compare train.csv new.csv --algo knn. Checks only raise severity, never lower it.",
        ],
    },
    "0.16.1": {
        "title": "Fixes, and a drift check for your tests",
        "items": [
            "A baseline column that never varied (always 0) is no longer invisible to a Guard "
            "or lock when it jumps to a new value.",
            "Chi-square no longer explodes when a brand-new category appears.",
            "compare --thresholds-file now scores health like a normal compare and writes real "
            "HTML/TXT reports.",
            "New: psiwatch.assert_no_drift(old, new) for pytest.",
        ],
    },
    "0.16.0": {
        "title": "Guard your deployed model",
        "items": [
            "save_baseline(X_train, 'model.joblib') saves a data fingerprint next to the model "
            "and records the model file's hash, so a baseline from an older model is flagged.",
            "Guard watches live inputs in a rolling window and alerts (log, webhook or callback) "
            "when they drift. Use @guard.watch on any Flask / FastAPI / plain function, sync or async.",
            "Checks run in a background thread, are thread-safe, and can never break a prediction.",
            "psiwatch lock train.csv --model model.joblib  and  psiwatch check new.csv --model model.joblib.",
        ],
    },
    "0.15.1": {
        "title": "See what's new from the CLI",
        "items": [
            "psiwatch version now shows the highlights of your installed release "
            "and a link to the full changelog.",
            "psiwatch version --short prints only the version number (for scripts).",
            "README restructured; full release history moved to CHANGELOG.md.",
        ],
    },
    "0.15.0": {
        "title": "Free-text column drift",
        "items": [
            "Text columns (chat messages, reviews, tickets) are auto-detected and analysed: "
            "vocabulary drift, rising/falling/new words, unseen-word rate, script/language mix, "
            "length and structure.",
            "Pure Python, zero dependencies, no models. Tamil/Hindi/CJK tokenised correctly.",
            "New flags: --text-columns a,b  and  --no-text-detect (config: text_columns, detect_text).",
            "A text column that used to show as [categorical] now shows as [text].",
        ],
    },
    "0.14.0": {
        "title": "Drift charts",
        "items": [
            "--plot drift.png draws baseline-vs-new charts (pip install psiwatch[charts]).",
            "--embed-chart puts the chart inside the HTML report.",
        ],
    },
}


def format_whatsnew(version):
    """Return the 'what's new' text for `version` (always ends with the changelog link)."""
    entry = NOTES.get(version)
    lines = []
    if entry:
        lines.append(f"What's new in {version} — {entry['title']}")
        lines.extend(f"  • {item}" for item in entry["items"])
        lines.append("")
    lines.append(f"Full changelog: {CHANGELOG_URL}")
    return "\n".join(lines)
