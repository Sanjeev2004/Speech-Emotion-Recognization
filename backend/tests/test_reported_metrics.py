"""The numbers in the README must be the numbers in reports/leaderboard.json.

Accuracy, UAR, and macro-F1 are recomputed from each stored confusion matrix.
Nothing here is a new measurement.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust"]
README_NAMES = {
    "BiLSTM + attention": "bilstm",
    "SVM (RBF)": "svm",
    "Random Forest": "random_forest",
}


def _metrics(cm: np.ndarray):
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum()
    accuracy = float(np.trace(cm) / total)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return accuracy, float(recall.mean()), float(f1.mean()), f1


def _load():
    return json.loads((ROOT / "reports" / "leaderboard.json").read_text())


def test_confusion_matrices_match_stored_metrics():
    lb = _load()
    assert lb["runs"], "leaderboard has no runs"
    for run in lb["runs"]:
        for _dataset, metrics in run["test"].items():
            acc, uar, macro, per = _metrics(metrics["confusion_matrix"])
            assert metrics["n"] == int(np.asarray(metrics["confusion_matrix"]).sum())
            assert abs(acc - metrics["accuracy"]) < 1e-12
            assert abs(uar - metrics["uar"]) < 1e-12
            assert abs(macro - metrics["macro_f1"]) < 1e-12
            stored = [metrics["per_class_f1"][e] for e in EMOTIONS]
            assert np.max(np.abs(per - stored)) < 1e-12


def test_flat_rows_match_the_run_records():
    lb = _load()
    by_key = {
        (run["model"], run["train_dataset"], ds): metrics
        for run in lb["runs"]
        for ds, metrics in run["test"].items()
    }
    assert len(lb["rows"]) == len(by_key)
    for row in lb["rows"]:
        metrics = by_key[(row["model"], row["train_dataset"], row["test_dataset"])]
        assert abs(row["accuracy"] - metrics["accuracy"]) < 1e-6
        assert abs(row["uar"] - metrics["uar"]) < 1e-6
        assert abs(row["macro_f1"] - metrics["macro_f1"]) < 1e-6
        assert row["n_test"] == metrics["n"]


def test_shipped_model_card_matches_leaderboard():
    lb = _load()
    meta = json.loads((ROOT / "backend" / "models" / "bilstm__cremad.json").read_text())
    metrics = next(
        run["test"]["cremad"]
        for run in lb["runs"]
        if run["model"] == "bilstm" and run["train_dataset"] == "cremad"
    )
    assert meta["test_accuracy"] == metrics["accuracy"]
    assert meta["test_uar"] == metrics["uar"]
    assert meta["n_params"] == next(r["n_params"] for r in lb["runs"] if r["model"] == "bilstm")
    assert meta["emotions"] == EMOTIONS


def _results_section(readme: str) -> str:
    start = readme.index("## 2. Results so far")
    end = readme.index("## 3.", start)
    return readme[start:end]


def _readme_table(section: str) -> dict[str, tuple[float, float, float]]:
    found = {}
    for line in section.splitlines():
        if not line.startswith("|") or "Rank" in line or line.startswith("|---"):
            continue
        cells = [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5 or cells[1] not in README_NAMES:
            continue
        found[README_NAMES[cells[1]]] = (float(cells[2]), float(cells[3]), float(cells[4]))
    return found


def test_readme_table_matches_leaderboard_rounded_to_3_decimals():
    lb = _load()
    section = _results_section((ROOT / "README.md").read_text())
    table = _readme_table(section)
    published = {
        run["model"]: run["test"][run["train_dataset"]]
        for run in lb["runs"]
        if run["train_dataset"] in run["test"]
    }
    assert set(table) == set(published)
    for name, metrics in published.items():
        got = table[name]
        assert got == (
            round(metrics["accuracy"], 3),
            round(metrics["uar"], 3),
            round(metrics["macro_f1"], 3),
        )
    assert "1,147" in section


def test_readme_bilstm_detail_matches_confusion_matrix():
    lb = _load()
    metrics = next(run["test"]["cremad"] for run in lb["runs"] if run["model"] == "bilstm")
    section = _results_section((ROOT / "README.md").read_text())
    _, _, _, per = _metrics(metrics["confusion_matrix"])
    expected = [f"{round(float(v), 3):.3f}" for v in per]
    assert "| " + " | ".join(expected) + " |" in section

    rows = []
    for line in section.splitlines():
        cells = [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] in EMOTIONS:
            rows.append([int(c) for c in cells[1:7]])
    assert rows == metrics["confusion_matrix"]


def test_readme_does_not_revive_untracked_claims():
    text = (ROOT / "README.md").read_text()
    # These figures were in an older README and are not produced by any file in the repo.
    for phrase in ("2e-7", "215 MB", "52.5%", "120 real"):
        assert phrase not in text, phrase
