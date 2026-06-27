"""Orchestration: load IMDB, build one shared split, run the selected models.

:func:`run_benchmark` is the single entry point that ties the modules together so
every model family is trained and evaluated on identical data with identical
metrics. The transformer family is opt-in because of its compute cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .classical import train_classical_models
from .data import DEFAULT_SEED, DatasetSplits, load_imdb
from .evaluate import ModelResult, results_table

# The model families the CLI exposes.
ALL_FAMILIES: tuple[str, ...] = ("classical", "lstm", "transformer")


@dataclass
class BenchmarkConfig:
    """Configuration for one benchmark run.

    Attributes
    ----------
    families:
        Which model families to run; subset of :data:`ALL_FAMILIES`.
    sample_size:
        Per-split cap for fast CPU runs (``0`` = full dataset). See
        :func:`~sentiment_benchmark.data.load_imdb`.
    feature:
        Classical feature type, ``"tfidf"`` or ``"bow"``.
    val_fraction, seed:
        Split controls, shared across every model.
    lstm_epochs, transformer_epochs:
        Per-family epoch budgets for the deep models.
    device:
        Torch device override for the deep models (``None`` = auto).
    """

    families: tuple[str, ...] = ("classical", "lstm")
    sample_size: int = 2000
    feature: str = "tfidf"
    val_fraction: float = 0.1
    seed: int = DEFAULT_SEED
    lstm_epochs: int = 3
    transformer_epochs: int = 1
    device: str | None = None
    extra: dict[str, object] = field(default_factory=dict)


@dataclass
class BenchmarkOutput:
    """The result of a benchmark run.

    Attributes
    ----------
    table:
        Tidy results frame (one row per model), sorted by F1 descending.
    results:
        The raw per-model :class:`~sentiment_benchmark.evaluate.ModelResult` records.
    splits:
        The shared split the models were trained on (for inspection/reuse).
    config:
        The configuration used.
    """

    table: pd.DataFrame
    results: list[ModelResult]
    splits: DatasetSplits
    config: BenchmarkConfig


def run_benchmark(config: BenchmarkConfig) -> BenchmarkOutput:
    """Run the benchmark for the configured model families.

    Loads IMDB once, builds the shared stratified split once, then trains and
    evaluates each selected family on that exact split.

    Parameters
    ----------
    config:
        The run configuration.

    Returns
    -------
    BenchmarkOutput
        The results table, raw records, the shared split, and the config.

    Raises
    ------
    ValueError
        If an unknown family is requested.
    ImportError
        If a deep family is requested without the ``nlp`` extra installed
        (re-raised with an actionable message).
    """
    unknown = set(config.families) - set(ALL_FAMILIES)
    if unknown:
        raise ValueError(
            f"unknown model family/families: {sorted(unknown)}; "
            f"available: {ALL_FAMILIES}"
        )

    splits = load_imdb(
        sample_size=config.sample_size,
        val_fraction=config.val_fraction,
        seed=config.seed,
    )

    results: list[ModelResult] = []

    if "classical" in config.families:
        results.extend(
            train_classical_models(splits, feature=config.feature)
        )

    if "lstm" in config.families:
        # ``train_lstm`` imports torch lazily and raises a clear, actionable
        # ImportError itself if the ``nlp`` extra is missing (see ``lstm.py``),
        # so the missing-dependency message surfaces from the call, not a deep
        # import trace.
        from .lstm import train_lstm

        results.append(
            train_lstm(
                splits,
                epochs=config.lstm_epochs,
                seed=config.seed,
                device=config.device,
            )
        )

    if "transformer" in config.families:
        # As with the LSTM, ``train_transformer`` checks for torch + transformers
        # at call time and raises an actionable ImportError if the ``nlp`` extra
        # is missing (see ``transformer.py``).
        from .transformer import train_transformer

        results.append(
            train_transformer(
                splits,
                epochs=config.transformer_epochs,
                seed=config.seed,
                device=config.device,
            )
        )

    table = results_table(results)
    return BenchmarkOutput(
        table=table,
        results=results,
        splits=splits,
        config=config,
    )
