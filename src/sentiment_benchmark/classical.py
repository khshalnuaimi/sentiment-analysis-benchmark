"""Classical machine-learning baselines on Bag-of-Words / TF-IDF features.

Three linear classifiers share one vectorizer fitted on the (cleaned) training
text:

- Multinomial Naive Bayes -- a fast generative baseline.
- Logistic Regression -- a regularized linear discriminative model.
- Linear SVM (:class:`~sklearn.svm.LinearSVC`) -- a large-margin linear classifier.

A fresh vectorizer is fitted per model on the (cleaned) training text and reused
at predict time, so the exact same fitted vocabulary and weighting score the test
split. The vectorizer fit and the classifier fit are timed separately so the
result records can report a model-fit-only ``fit_seconds`` that is comparable to
the deep models.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .data import DEFAULT_SEED, DatasetSplits
from .evaluate import ModelResult, compute_metrics
from .preprocess import build_vectorizer, clean_texts

# Model name -> factory. Each factory returns a fresh, unfitted estimator.
_CLASSICAL_MODELS: dict[str, Callable[[], ClassifierMixin]] = {
    "naive_bayes": lambda: MultinomialNB(),
    "logreg": lambda: LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=DEFAULT_SEED,
    ),
    "linear_svm": lambda: LinearSVC(C=1.0, random_state=DEFAULT_SEED),
}


def available_classical_models() -> tuple[str, ...]:
    """Return the names of the classical models this module can train."""
    return tuple(_CLASSICAL_MODELS)


def train_classical_models(
    splits: DatasetSplits,
    feature: str = "tfidf",
    models: list[str] | None = None,
    max_features: int = 20_000,
    ngram_range: tuple[int, int] = (1, 2),
) -> list[ModelResult]:
    """Train and evaluate the classical baselines on a shared feature space.

    A fresh vectorizer (identically configured) is fitted on the cleaned training
    text per model and reused to transform the test split, so every classical
    model sees the same feature space derived from training data alone.

    Parameters
    ----------
    splits:
        The shared train/validation/test split.
    feature:
        ``"tfidf"`` or ``"bow"``; see
        :func:`~sentiment_benchmark.preprocess.build_vectorizer`.
    models:
        Subset of model names to train; defaults to all of
        :func:`available_classical_models`.
    max_features, ngram_range:
        Vectorizer hyperparameters, shared across the models.

    Returns
    -------
    list[ModelResult]
        One result per trained model, scored on the test split.

    Raises
    ------
    ValueError
        If an unknown model name is requested.
    """
    selected = models or list(_CLASSICAL_MODELS)
    unknown = set(selected) - set(_CLASSICAL_MODELS)
    if unknown:
        raise ValueError(
            f"unknown classical model(s): {sorted(unknown)}; "
            f"available: {available_classical_models()}"
        )

    # Cleaning is shared across the classical models, so time it once and fold it
    # into every model's end-to-end timing.
    clean_start = time.perf_counter()
    train_clean = clean_texts(splits.train_texts)
    test_clean = clean_texts(splits.test_texts)
    clean_seconds = time.perf_counter() - clean_start
    y_test = splits.test_labels

    results: list[ModelResult] = []
    for name in selected:
        # A fresh vectorizer per model keeps each pipeline self-contained; the
        # configuration (and therefore the fitted vocabulary on identical data)
        # is the same across models.
        vectorizer = build_vectorizer(
            kind=feature,
            max_features=max_features,
            ngram_range=ngram_range,
        )
        clf = _CLASSICAL_MODELS[name]()

        # Fit the vectorizer and classifier separately so the two timings
        # stay separate: ``fit_seconds`` is the classifier fit
        # alone (no feature extraction), ``end_to_end_seconds`` adds the shared
        # cleaning plus this model's TF-IDF/BoW fit. The same fitted vectorizer
        # transforms the test split (outside both timings), so the fitted
        # vocabulary is reused at predict time.
        vec_start = time.perf_counter()
        x_train = vectorizer.fit_transform(train_clean)
        vec_seconds = time.perf_counter() - vec_start

        fit_start = time.perf_counter()
        clf.fit(x_train, splits.train_labels)
        fit_seconds = time.perf_counter() - fit_start

        x_test = vectorizer.transform(test_clean)
        y_pred = np.asarray(clf.predict(x_test))
        metrics = compute_metrics(y_test, y_pred)
        results.append(
            ModelResult(
                name=name,
                family="classical",
                fit_seconds=fit_seconds,
                end_to_end_seconds=clean_seconds + vec_seconds + fit_seconds,
                extra={"feature": feature, "max_features": max_features},
                **metrics,
            )
        )
    return results
