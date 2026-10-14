"""IMDB data loading, stratified splitting, and subsampling.

The dataset is the Large Movie Review Dataset (Maas et al., 2011), fetched at
runtime through HuggingFace ``datasets`` and cached locally. The data is never
vendored into the repository.

The canonical IMDB release ships a 25,000-review training split and a 25,000-review
test split, each balanced 50/50 between positive and negative reviews. We hold the
official test split aside as the benchmark test set and carve a stratified
validation set out of the official training split, so every model is scored on the
same examples with the same train/validation/test boundaries.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

# Single global seed. Every split and every model that accepts a seed uses this,
# so reruns are reproducible and all model families see identical data.
DEFAULT_SEED: int = 42

# Canonical HuggingFace Hub repo id for the IMDB dataset. The bare alias "imdb"
# was retired in ``datasets`` 5 / ``huggingface_hub`` 1.x, which require the
# explicit ``namespace/name`` form; ``stanfordnlp/imdb`` is the official mirror.
_IMDB_REPO_ID: str = "stanfordnlp/imdb"

# Local cache directory for the HuggingFace download (kept out of version control).
_DEFAULT_CACHE_DIR = os.path.join(
    # Three levels up from src/sentiment_benchmark/data.py is the repository root.
    # A fourth escaped the repo entirely and wrote the cache beside it, outside
    # .gitignore's ``data/`` rule; the sibling repos use parents[2] for the same
    # reason. Keep this in step with the docstring below, which promises
    # ``data/hf_cache`` inside the repository.
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "data",
    "hf_cache",
)


@dataclass(frozen=True)
class DatasetSplits:
    """A train/validation/test split of texts and binary labels.

    Labels follow the IMDB convention: ``0`` is a negative review and ``1`` is a
    positive review. Each ``*_texts`` list aligns positionally with its
    ``*_labels`` array.
    """

    train_texts: list[str]
    train_labels: np.ndarray
    val_texts: list[str]
    val_labels: np.ndarray
    test_texts: list[str]
    test_labels: np.ndarray

    @property
    def label_names(self) -> tuple[str, str]:
        """Human-readable class names, indexed by label value."""
        return ("negative", "positive")

    def sizes(self) -> dict[str, int]:
        """Return the number of examples in each split."""
        return {
            "train": len(self.train_texts),
            "val": len(self.val_texts),
            "test": len(self.test_texts),
        }


def _stratified_subsample(
    texts: list[str],
    labels: np.ndarray,
    n: int,
    seed: int,
) -> tuple[list[str], np.ndarray]:
    """Take a class-balanced subsample of ``n`` examples.

    Returns all examples unchanged when ``n`` is non-positive or already covers
    the full set. Uses a stratified split so the positive/negative balance of the
    subsample matches the source.
    """
    if n <= 0 or n >= len(texts):
        return texts, labels
    idx = np.arange(len(texts))
    keep_idx, _ = train_test_split(
        idx,
        train_size=n,
        random_state=seed,
        stratify=labels,
    )
    keep_idx.sort()
    return [texts[i] for i in keep_idx], labels[keep_idx]


def load_imdb(
    sample_size: int = 0,
    val_fraction: float = 0.1,
    seed: int = DEFAULT_SEED,
    cache_dir: str | None = None,
) -> DatasetSplits:
    """Load IMDB and return a fixed stratified train/validation/test split.

    Parameters
    ----------
    sample_size:
        If greater than zero, cap the *training* split (after carving out the
        validation set) to this many examples and the test split to the same
        count, both class-balanced. Use this for fast CPU demo runs. ``0`` keeps
        the full dataset.
    val_fraction:
        Fraction of the official IMDB training split to hold out as validation.
    seed:
        Random seed for the validation carve-out and any subsampling.
    cache_dir:
        Directory for the HuggingFace download cache. Defaults to ``data/hf_cache``
        inside the repository.

    Returns
    -------
    DatasetSplits
        Texts and labels for the train, validation, and test splits.

    Notes
    -----
    The official IMDB test split is held out verbatim, so it never overlaps the
    training or validation data. The validation set is a stratified slice of the
    official training split, leaving the remainder for training.

    Raises
    ------
    ValueError
        If ``sample_size`` is negative or equals 1 (a stratified two-class
        subsample needs at least one example per class), or if ``val_fraction``
        is not strictly between 0 and 1.
    """
    # ``sample_size == 0`` means "use the full dataset"; any positive value caps
    # the splits. A value of 1 cannot be class-balanced across two classes, and a
    # negative value is meaningless. Reject both up front with a clear message
    # rather than letting ``train_test_split`` raise a cryptic error deep inside.
    if sample_size < 0:
        raise ValueError(
            f"sample_size must be >= 0 (0 = full dataset), got {sample_size}"
        )
    if sample_size == 1:
        raise ValueError(
            "sample_size must be 0 (full) or >= 2 so the stratified subsample "
            f"can hold both classes, got {sample_size}"
        )
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(
            f"val_fraction must be strictly between 0 and 1, got {val_fraction}"
        )

    # ``datasets`` is a core dependency (every run fetches IMDB through it), but
    # it is imported lazily here so merely importing the package stays cheap and
    # tests can monkeypatch a synthetic ``datasets`` stand-in.
    from datasets import load_dataset

    resolved_cache = cache_dir or _DEFAULT_CACHE_DIR
    os.makedirs(resolved_cache, exist_ok=True)

    dataset = load_dataset(_IMDB_REPO_ID, cache_dir=resolved_cache)

    train_texts_full = list(dataset["train"]["text"])
    train_labels_full = np.asarray(dataset["train"]["label"], dtype=np.int64)
    test_texts = list(dataset["test"]["text"])
    test_labels = np.asarray(dataset["test"]["label"], dtype=np.int64)

    # Stratified validation carve-out from the official training split.
    train_idx, val_idx = train_test_split(
        np.arange(len(train_texts_full)),
        test_size=val_fraction,
        random_state=seed,
        stratify=train_labels_full,
    )
    train_texts = [train_texts_full[i] for i in train_idx]
    train_labels = train_labels_full[train_idx]
    val_texts = [train_texts_full[i] for i in val_idx]
    val_labels = train_labels_full[val_idx]

    if sample_size > 0:
        train_texts, train_labels = _stratified_subsample(
            train_texts, train_labels, sample_size, seed
        )
        # Keep validation proportional to the requested training size but small.
        val_n = max(2, int(round(sample_size * val_fraction)))
        val_texts, val_labels = _stratified_subsample(
            val_texts, val_labels, val_n, seed
        )
        test_texts, test_labels = _stratified_subsample(
            test_texts, test_labels, sample_size, seed
        )

    return DatasetSplits(
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        test_texts=test_texts,
        test_labels=test_labels,
    )
