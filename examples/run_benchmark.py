"""Command-line runner for the IMDB sentiment benchmark.

Examples
--------
Run the classical + LSTM families on a 2,000-review subsample (CPU, minutes;
needs the ``nlp`` extra; use ``--models classical`` with the core install)::

    uv run python examples/run_benchmark.py --models classical,lstm --sample-size 2000

Add the DistilBERT transformer (needs the ``nlp`` extra; slower)::

    uv run python examples/run_benchmark.py \
        --models classical,lstm,transformer --sample-size 1000

The runner prints the results table, writes ``results.csv`` and ``results.md``
plus a comparison bar chart to ``examples/outputs/``.
"""

from __future__ import annotations

import argparse
import os
import sys

# Make ``src/`` importable when run directly (without an editable install).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from sentiment_benchmark import DEFAULT_SEED  # noqa: E402
from sentiment_benchmark.benchmark import (  # noqa: E402
    ALL_FAMILIES,
    BenchmarkConfig,
    run_benchmark,
)
from sentiment_benchmark.evaluate import table_to_markdown  # noqa: E402

_OUTPUT_DIR = os.path.join(_REPO_ROOT, "examples", "outputs")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark classical, LSTM, and transformer models on IMDB."
    )
    parser.add_argument(
        "--models",
        default="classical,lstm",
        help=(
            "comma-separated model families to run "
            f"(any of: {','.join(ALL_FAMILIES)}); default: classical,lstm"
        ),
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2000,
        help="per-split example cap for fast CPU runs; 0 = full dataset",
    )
    parser.add_argument(
        "--feature",
        choices=("tfidf", "bow"),
        default="tfidf",
        help="classical feature type; default: tfidf",
    )
    parser.add_argument(
        "--lstm-epochs", type=int, default=3, help="LSTM training epochs"
    )
    parser.add_argument(
        "--transformer-epochs",
        type=int,
        default=1,
        help="DistilBERT fine-tuning epochs",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="torch device for deep models (cpu/cuda/mps); default: auto",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="global random seed"
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="skip writing the comparison bar chart",
    )
    return parser.parse_args(argv)


def _save_plot(table, path: str) -> bool:
    """Write the accuracy/F1 comparison chart; return False if matplotlib is absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    import numpy as np

    models = list(table["model"])
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(6, len(models) * 1.6), 4.5))
    ax.bar(x - width / 2, table["accuracy"], width, label="Accuracy")
    ax.bar(x + width / 2, table["f1"], width, label="F1")
    ax.set_ylabel("Score")
    ax.set_title("IMDB sentiment benchmark: accuracy and F1 by model")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    families = tuple(f.strip() for f in args.models.split(",") if f.strip())

    config = BenchmarkConfig(
        families=families,
        sample_size=args.sample_size,
        feature=args.feature,
        seed=args.seed,
        lstm_epochs=args.lstm_epochs,
        transformer_epochs=args.transformer_epochs,
        device=args.device,
    )

    print(
        f"Running families={families} sample_size={args.sample_size} "
        f"feature={args.feature} seed={args.seed}",
        flush=True,
    )
    output = run_benchmark(config)
    print("\nSplit sizes:", output.splits.sizes())
    print("\nResults (sorted by F1):\n")
    print(table_to_markdown(output.table))

    os.makedirs(_OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(_OUTPUT_DIR, "results.csv")
    md_path = os.path.join(_OUTPUT_DIR, "results.md")
    output.table.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("# IMDB sentiment benchmark results\n\n")
        handle.write(
            f"Families: {', '.join(families)} | sample_size={args.sample_size} | "
            f"feature={args.feature} | seed={args.seed}\n\n"
        )
        handle.write(table_to_markdown(output.table))
        handle.write("\n")
    print(f"\nWrote {csv_path}")
    print(f"Wrote {md_path}")

    if not args.no_plot:
        plot_path = os.path.join(_OUTPUT_DIR, "comparison.png")
        if _save_plot(output.table, plot_path):
            print(f"Wrote {plot_path}")
        else:
            print("matplotlib not installed; skipped comparison chart")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
