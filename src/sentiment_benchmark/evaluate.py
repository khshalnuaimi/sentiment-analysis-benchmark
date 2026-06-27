"""Metrics, per-model result records, and results-table assembly.

All models report the same four classification metrics plus two consistently
defined wall-clock timings, so the comparison is apples-to-apples. Metrics use
binary averaging with the positive class (label ``1``) as the target, which is
the standard convention for this dataset.

Timing is reported on two boundaries that mean the same thing for every family:

- ``fit_seconds`` -- model fit only (the classical ``pipeline.fit`` excluding the
  vectorizer, the LSTM/transformer training loop), the apples-to-apples
  "how long to learn the weights" number.
- ``end_to_end_seconds`` -- the full per-family pipeline: text cleaning plus
  feature extraction / tokenization plus the fit. This is what a user actually
  waits for.

Reporting both avoids the earlier trap where the classical timing happened to
include the TF-IDF fit while the deep models' timing started only after encoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


@dataclass
class ModelResult:
    """The outcome of training and evaluating one model on the test split.

    Attributes
    ----------
    name:
        Human-readable model name (appears in the results table).
    family:
        Model family: ``"classical"``, ``"lstm"``, or ``"transformer"``.
    accuracy, precision, recall, f1:
        Test-set metrics in ``[0, 1]``.
    fit_seconds:
        Wall-clock time for the model fit only (no cleaning/encoding), consistent
        across families.
    end_to_end_seconds:
        Wall-clock time for the full per-family pipeline: cleaning plus feature
        extraction / tokenization plus the fit.
    extra:
        Optional free-form metadata (e.g. feature type, epochs).
    """

    name: str
    family: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    fit_seconds: float
    end_to_end_seconds: float
    extra: dict[str, object] = field(default_factory=dict)


def compute_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 for binary predictions.

    Precision, recall, and F1 are reported for the positive class (label ``1``)
    using binary averaging. Division-by-zero (a class never predicted) yields
    ``0.0`` rather than a warning, which keeps tiny-sample demo runs clean.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.
    y_pred:
        Predicted binary labels, aligned with ``y_true``.

    Returns
    -------
    dict[str, float]
        Keys ``accuracy``, ``precision``, ``recall``, ``f1``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def results_table(results: list[ModelResult]) -> pd.DataFrame:
    """Assemble per-model results into a tidy, sorted table.

    Rows are ordered by descending F1 so the strongest model is on top. The
    returned frame uses explicit column ordering and plain Python/NumPy dtypes to
    avoid any version-dependent pandas inference.

    Parameters
    ----------
    results:
        One :class:`ModelResult` per model.

    Returns
    -------
    pandas.DataFrame
        Columns: ``model``, ``family``, ``accuracy``, ``precision``, ``recall``,
        ``f1``, ``fit_seconds``, ``end_to_end_seconds``.
    """
    rows = [
        {
            "model": r.name,
            "family": r.family,
            "accuracy": r.accuracy,
            "precision": r.precision,
            "recall": r.recall,
            "f1": r.f1,
            "fit_seconds": r.fit_seconds,
            "end_to_end_seconds": r.end_to_end_seconds,
        }
        for r in results
    ]
    columns = [
        "model",
        "family",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fit_seconds",
        "end_to_end_seconds",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if not frame.empty:
        frame = frame.sort_values(
            "f1", ascending=False, kind="stable"
        ).reset_index(drop=True)
    return frame


def table_to_markdown(frame: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    """Render a results frame as a GitHub-flavoured Markdown table.

    Implemented directly rather than via ``DataFrame.to_markdown`` so there is no
    dependency on the optional ``tabulate`` package and the output is stable
    across pandas versions.
    """
    if frame.empty:
        return "_No results._"

    def fmt(col: str, value: object) -> str:
        if col in {
            "accuracy",
            "precision",
            "recall",
            "f1",
            "fit_seconds",
            "end_to_end_seconds",
        }:
            return float_format.format(float(value))  # type: ignore[arg-type]
        return str(value)

    headers = list(frame.columns)
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(fmt(col, row[col]) for col in headers) + " |"
        for _, row in frame.iterrows()
    ]
    return "\n".join([header_line, sep_line, *body_lines])
