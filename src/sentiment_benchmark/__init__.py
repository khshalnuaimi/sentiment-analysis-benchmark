"""Reproducible sentiment-analysis benchmark on the IMDB movie-review dataset.

This package compares classical machine-learning, deep-learning, and transformer
models for binary sentiment classification under one preprocessing path and one
fixed stratified train/validation/test split, so the numbers are comparable
across model families.

Public API
----------
- :data:`DEFAULT_SEED` -- the global random seed used for every split and model.
- :class:`DatasetSplits` -- container for the train/validation/test split.
- :func:`load_imdb` -- fetch IMDB via HuggingFace ``datasets`` and split it.
- :func:`clean_text` -- the single text-cleaning path for classical/LSTM models.
- :func:`build_vectorizer` -- construct a Bag-of-Words or TF-IDF vectorizer.
- :func:`train_classical_models` -- train Naive Bayes, LogReg and Linear SVM.
- :class:`LSTMClassifier` / :func:`train_lstm` -- a from-scratch LSTM classifier.
- :func:`train_transformer` -- optional DistilBERT fine-tuning (``nlp`` extra).
- :func:`compute_metrics` / :class:`ModelResult` -- metrics and result records.
- :func:`results_table` -- assemble per-model results into a tidy table.
- :func:`run_benchmark` -- orchestrate the whole benchmark end to end.
"""

from __future__ import annotations

from .benchmark import BenchmarkConfig, run_benchmark
from .classical import train_classical_models
from .data import DEFAULT_SEED, DatasetSplits, load_imdb
from .evaluate import ModelResult, compute_metrics, results_table
from .lstm import LSTMClassifier, train_lstm
from .preprocess import build_vectorizer, clean_text

__all__ = [
    "DEFAULT_SEED",
    "BenchmarkConfig",
    "DatasetSplits",
    "LSTMClassifier",
    "ModelResult",
    "build_vectorizer",
    "clean_text",
    "compute_metrics",
    "load_imdb",
    "results_table",
    "run_benchmark",
    "train_classical_models",
    "train_lstm",
]

# The transformer path needs torch + transformers (the optional ``nlp`` extra),
# but those are imported lazily inside ``train_transformer`` itself, so this
# re-export succeeds in a core-only install too. Calling the function without the
# extra raises a clear ImportError at call time. The try/except keeps the import
# defensive in case the module's own top-level imports ever change.
try:  # pragma: no cover - defensive
    from .transformer import train_transformer as train_transformer

    __all__.append("train_transformer")
except ImportError:  # pragma: no cover
    pass

__version__ = "0.1.0"
