"""Tests for the stratified split: reproducibility, stratification, no leakage.

These tests do not download IMDB. They monkeypatch ``datasets.load_dataset`` with a
small synthetic stand-in that mimics the IMDB schema (a ``train`` and ``test`` split
each exposing ``text`` and ``label``), so the split logic is exercised
deterministically and offline.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from sentiment_benchmark.data import DEFAULT_SEED, load_imdb


class _FakeSplit:
    """Mimics a HuggingFace split: ``split["text"]`` / ``split["label"]``."""

    def __init__(self, texts: list[str], labels: list[int]) -> None:
        self._data = {"text": texts, "label": labels}

    def __getitem__(self, key: str) -> list:
        return self._data[key]


def _make_fake_dataset(n_train: int = 400, n_test: int = 200) -> dict[str, _FakeSplit]:
    def build(split: str, n: int) -> _FakeSplit:
        labels = [0] * (n // 2) + [1] * (n - n // 2)
        # A unique per-review marker (split name + index) guarantees every review
        # text is distinct, so set-based disjointness checks reflect the split
        # logic rather than incidental string collisions in synthetic data.
        texts = [
            ("good wonderful film " if lbl == 1 else "bad terrible film ")
            + f"id_{split}_{i}"
            for i, lbl in enumerate(labels)
        ]
        return _FakeSplit(texts, labels)

    return {"train": build("train", n_train), "test": build("test", n_test)}


@pytest.fixture()
def patched_datasets(monkeypatch: pytest.MonkeyPatch):
    """Install a fake ``datasets`` whose ``load_dataset`` returns synthetic IMDB."""
    fake = _make_fake_dataset()
    module = types.ModuleType("datasets")
    module.load_dataset = lambda *args, **kwargs: fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", module)
    return fake


def test_split_is_reproducible(patched_datasets) -> None:
    a = load_imdb(sample_size=100, seed=DEFAULT_SEED)
    b = load_imdb(sample_size=100, seed=DEFAULT_SEED)
    assert a.train_texts == b.train_texts
    assert np.array_equal(a.train_labels, b.train_labels)
    assert a.val_texts == b.val_texts
    assert a.test_texts == b.test_texts


def test_splits_are_disjoint_no_leakage(patched_datasets) -> None:
    splits = load_imdb(sample_size=100, seed=DEFAULT_SEED)
    train = set(splits.train_texts)
    val = set(splits.val_texts)
    test = set(splits.test_texts)
    # The official test split is held out, and the synthetic texts are unique.
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    # Train and validation come from disjoint index sets of the training split.
    assert train.isdisjoint(val)


def test_split_is_stratified(patched_datasets) -> None:
    splits = load_imdb(sample_size=0, seed=DEFAULT_SEED)
    # The synthetic data is balanced; a stratified split keeps each split balanced.
    for labels in (splits.train_labels, splits.val_labels, splits.test_labels):
        pos = float(np.mean(labels))
        assert 0.45 <= pos <= 0.55


def test_subsample_caps_sizes(patched_datasets) -> None:
    splits = load_imdb(sample_size=50, seed=DEFAULT_SEED)
    sizes = splits.sizes()
    assert sizes["train"] == 50
    assert sizes["test"] == 50
    # Validation is proportional to the requested training size and small.
    assert sizes["val"] >= 2


def test_label_names(patched_datasets) -> None:
    splits = load_imdb(sample_size=20, seed=DEFAULT_SEED)
    assert splits.label_names == ("negative", "positive")


def test_negative_sample_size_raises() -> None:
    # Validation fires before any dataset access, so no fixture is needed.
    with pytest.raises(ValueError, match="sample_size"):
        load_imdb(sample_size=-5)


def test_sample_size_one_raises() -> None:
    # A single-example subsample cannot be class-balanced across two classes.
    with pytest.raises(ValueError, match="sample_size"):
        load_imdb(sample_size=1)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_val_fraction_out_of_bounds_raises(bad: float) -> None:
    with pytest.raises(ValueError, match="val_fraction"):
        load_imdb(sample_size=10, val_fraction=bad)
