"""Which trained model the export step would ship, and parameter counts the README quotes."""
from pathlib import Path

import pandas as pd
import pytest

from ser.compare import best_deployable
from ser.export_onnx import main as export_main
from ser.models import build_model

ROOT = Path(__file__).resolve().parents[2]


def test_published_leaderboard_selects_the_shipped_bilstm():
    df = pd.read_csv(ROOT / "reports" / "leaderboard.csv")
    row = best_deployable(df)
    assert (row.model, row.train_dataset) == ("bilstm", "cremad"), (
        "The export choice no longer matches backend/models/bilstm__cremad. "
        "Re-export, update the model card and README, then update this pair."
    )


def test_combined_run_wins_when_it_exists_and_classical_models_do_not():
    df = pd.DataFrame([
        {"model": "bilstm", "train_dataset": "cremad", "test_dataset": "cremad", "uar": 0.90, "macro_f1": 0.90},
        {"model": "cnn2d", "train_dataset": "combined", "test_dataset": "combined", "uar": 0.40, "macro_f1": 0.40},
        {"model": "svm", "train_dataset": "combined", "test_dataset": "combined", "uar": 0.99, "macro_f1": 0.99},
        {"model": "bilstm", "train_dataset": "cremad", "test_dataset": "ravdess", "uar": 0.10, "macro_f1": 0.10},
    ])
    row = best_deployable(df)
    assert (row.model, row.train_dataset) == ("cnn2d", "combined")


def test_falls_back_to_the_dataset_that_was_actually_trained():
    df = pd.DataFrame([
        {"model": "svm", "train_dataset": "cremad", "test_dataset": "cremad", "uar": 0.99, "macro_f1": 0.90},
        {"model": "random_forest", "train_dataset": "cremad", "test_dataset": "cremad", "uar": 0.70, "macro_f1": 0.70},
        {"model": "bilstm", "train_dataset": "cremad", "test_dataset": "cremad", "uar": 0.53, "macro_f1": 0.52},
    ])
    row = best_deployable(df)
    assert (row.model, row.train_dataset) == ("bilstm", "cremad")


def test_empty_leaderboard_is_an_error():
    with pytest.raises(SystemExit):
        best_deployable(pd.DataFrame())


def test_export_cli_requires_a_run():
    with pytest.raises(SystemExit):
        export_main([])


def test_readme_parameter_counts():
    expected = {
        "bilstm": 628_615,
        "cnn2d": 1_174_182,
        "cnn_lstm": 1_341_094,
        "crnn_attention": 749_223,
    }
    for name, n in expected.items():
        model = build_model(name, 6)
        assert sum(p.numel() for p in model.parameters()) == n
