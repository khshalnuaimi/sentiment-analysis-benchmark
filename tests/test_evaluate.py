"""Tests for metric computation and results-table assembly against known values."""

from __future__ import annotations

import numpy as np

from sentiment_benchmark.evaluate import (
    ModelResult,
    compute_metrics,
    results_table,
    table_to_markdown,
)


def test_perfect_predictions() -> None:
    y_true = [0, 1, 0, 1]
    metrics = compute_metrics(y_true, y_true)
    assert metrics == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_known_confusion_matrix() -> None:
    # Construct a known confusion matrix for the positive class (label 1):
    # TP=2, FP=1, FN=1, TN=2.
    #   y_true: 1 1 1 0 0 0
    #   y_pred: 1 1 0 1 0 0
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0])
    metrics = compute_metrics(y_true, y_pred)
    # accuracy = (TP + TN) / N = (2 + 2) / 6
    assert metrics["accuracy"] == 4 / 6
    # precision = TP / (TP + FP) = 2 / 3
    assert abs(metrics["precision"] - 2 / 3) < 1e-12
    # recall = TP / (TP + FN) = 2 / 3
    assert abs(metrics["recall"] - 2 / 3) < 1e-12
    # f1 = 2 * P * R / (P + R) = 2/3
    assert abs(metrics["f1"] - 2 / 3) < 1e-12


def test_zero_division_is_safe() -> None:
    # Model never predicts the positive class -> precision/recall/f1 = 0, no error.
    y_true = [1, 1, 0, 0]
    y_pred = [0, 0, 0, 0]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["accuracy"] == 0.5


def test_results_table_sorted_by_f1_descending() -> None:
    results = [
        ModelResult("a", "classical", 0.8, 0.8, 0.8, 0.80, 1.0, 1.5),
        ModelResult("b", "classical", 0.9, 0.9, 0.9, 0.90, 2.0, 2.5),
        ModelResult("c", "lstm", 0.7, 0.7, 0.7, 0.70, 3.0, 3.5),
    ]
    table = results_table(results)
    assert list(table["model"]) == ["b", "a", "c"]
    assert list(table.columns) == [
        "model",
        "family",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fit_seconds",
        "end_to_end_seconds",
    ]


def test_results_table_empty() -> None:
    table = results_table([])
    assert table.empty
    assert table_to_markdown(table) == "_No results._"


def test_table_to_markdown_formats_floats() -> None:
    results = [ModelResult("m", "classical", 0.875, 0.5, 0.25, 0.3333, 1.5, 2.0)]
    md = table_to_markdown(results_table(results))
    assert "| model | family |" in md
    assert "fit_seconds | end_to_end_seconds |" in md
    assert "0.8750" in md  # accuracy formatted to 4 dp
    assert "| m | classical |" in md
