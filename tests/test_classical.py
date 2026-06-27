"""Tests for the classical models on a tiny synthetic, separable corpus."""

from __future__ import annotations

import numpy as np
import pytest

from sentiment_benchmark.classical import (
    available_classical_models,
    train_classical_models,
)
from sentiment_benchmark.data import DatasetSplits


def _synthetic_splits() -> DatasetSplits:
    """A small, linearly separable corpus: 'great' words positive, 'awful' negative."""
    pos = [
        "great wonderful brilliant superb",
        "great great fantastic excellent",
        "wonderful brilliant amazing great",
        "superb excellent wonderful great",
    ]
    neg = [
        "awful terrible horrible dreadful",
        "awful awful bad boring",
        "terrible horrible dreadful awful",
        "boring bad terrible awful",
    ]
    texts = pos + neg
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    return DatasetSplits(
        train_texts=texts,
        train_labels=labels,
        val_texts=texts,
        val_labels=labels,
        test_texts=texts,
        test_labels=labels,
    )


def test_all_classical_models_train_and_predict() -> None:
    splits = _synthetic_splits()
    results = train_classical_models(
        splits, feature="tfidf", max_features=50, ngram_range=(1, 1)
    )
    names = {r.name for r in results}
    assert names == set(available_classical_models())
    for r in results:
        assert r.family == "classical"
        for metric in (r.accuracy, r.precision, r.recall, r.f1):
            assert 0.0 <= metric <= 1.0
        # Both timing boundaries are non-negative and the end-to-end (clean +
        # vectorize + fit) is at least the model-fit-only time.
        assert r.fit_seconds >= 0.0
        assert r.end_to_end_seconds >= r.fit_seconds


def test_classical_models_learn_separable_corpus() -> None:
    # On a trivially separable corpus, every classical model should reach
    # perfect (or near-perfect) accuracy on the (identical) test split.
    splits = _synthetic_splits()
    results = train_classical_models(
        splits, feature="tfidf", max_features=50, ngram_range=(1, 1)
    )
    for r in results:
        assert r.accuracy >= 0.75, f"{r.name} underperformed: {r.accuracy}"


def test_bow_feature_path_runs() -> None:
    splits = _synthetic_splits()
    results = train_classical_models(
        splits, feature="bow", models=["logreg"], max_features=50, ngram_range=(1, 1)
    )
    assert len(results) == 1
    assert results[0].extra["feature"] == "bow"


def test_unknown_model_raises() -> None:
    splits = _synthetic_splits()
    with pytest.raises(ValueError):
        train_classical_models(splits, models=["random_forest"])
