# Sentiment analysis benchmark on IMDB

A reproducible benchmark comparing classical machine-learning, deep-learning, and transformer models for binary sentiment classification on the IMDB movie-review dataset.

[![Tests](https://github.com/khshalnuaimi/sentiment-analysis-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/khshalnuaimi/sentiment-analysis-benchmark/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)

## Overview

The task is binary sentiment classification: given a movie review, predict whether it is positive or negative. The IMDB dataset (Maas et al., 2011) is the standard benchmark for it, with 50,000 labelled reviews split evenly into 25,000 train and 25,000 test examples, balanced 50/50 across the two classes.

The point of this repository is not to win on accuracy alone. It is to put three model families on the **same** footing and read off the accuracy-versus-compute tradeoff:

- A bag-of-words logistic regression is trivially cheap and surprisingly hard to beat.
- An LSTM trained from scratch learns word order but needs more data and time.
- A fine-tuned transformer is the strongest model and the most expensive to run.

Within a run, all models are trained and scored on the same fixed, stratified train/validation/test split, so differences in a results table do not come from different reviews. A `--sample-size` flag lets the whole benchmark finish in minutes on a CPU; the same code scales to the full 50k reviews on a GPU.

## Models

| Family | Models | What it is |
| --- | --- | --- |
| Classical | Multinomial Naive Bayes, Logistic Regression, Linear SVM | Linear classifiers over Bag-of-Words / TF-IDF features (scikit-learn). Fast, strong baselines. |
| Deep | Bidirectional LSTM | A small PyTorch recurrent network trained from scratch: embedding to LSTM to linear head. Learns sequence structure. |
| Transformer | DistilBERT (fine-tuned) | A distilled BERT (Sanh et al., 2019) fine-tuned via HuggingFace `transformers`. The strong baseline; opt-in because of its compute cost. |

The classical and LSTM models use the same text cleaning steps (HTML stripping, lowercasing, and light punctuation normalization). The classical vectorizer also uses a negation-aware stop-word list that keeps "not", "no", "never", and similar words, which are often informative sentiment cues. The LSTM removes no stop words. The transformer deliberately uses its own subword tokenizer on the raw text instead: `distilbert-base-uncased` ships a WordPiece tokenizer that handles casing and normalization itself (it lowercases and strips accents as part of pretraining) and adds the model's own special tokens, so hand cleaning would only discard signal. That difference is intentional and documented in `preprocess.py` and `transformer.py`.

## Install

The project uses [uv](https://docs.astral.sh/uv/). The core install runs the **classical** models (scikit-learn) and includes `datasets`, which every run needs to fetch IMDB:

```bash
git clone https://github.com/khshalnuaimi/sentiment-analysis-benchmark.git
cd sentiment-analysis-benchmark
uv sync
```

The `nlp` extra adds the **LSTM and DistilBERT** models (PyTorch, transformers); the `viz` extra adds the comparison chart (matplotlib):

```bash
uv sync --extra nlp --extra viz
```

## Quickstart

Run the classical and LSTM families on a 2,000-review subsample (CPU, a few minutes; needs the `nlp` extra; use `--models classical` with the core install):

```bash
uv run python examples/run_benchmark.py --models classical,lstm --sample-size 2000
```

Add the DistilBERT transformer (slower; needs the `nlp` extra):

```bash
uv run python examples/run_benchmark.py --models classical,lstm,transformer --sample-size 1000
```

The IMDB dataset is downloaded on first run and cached under `data/` (gitignored). The runner prints a results table and writes `results.csv`, `results.md`, and a `comparison.png` bar chart to `examples/outputs/`.

To run the full benchmark on all 50k reviews, drop the cap with `--sample-size 0` and raise the deep-model budgets (use a GPU):

```bash
uv run python examples/run_benchmark.py --models classical,lstm,transformer \
  --sample-size 0 --lstm-epochs 5 --transformer-epochs 3 --device cuda
```

## Results

These are **measured** subsample results, not the full-50k ceiling. They were produced on Apple Silicon (M-series, `mps` device) with `seed=42` and TF-IDF features (`ngram_range=(1, 2)`, `max_features=20000`, negation-aware stop words). Two runs were needed because the families ran on different per-split sample sizes, so they are reported separately rather than forced into one misleading table; reproduction commands are under each table.

Each table reports two timing columns for every model family:

- **`fit_seconds`** — the model fit only (the classical classifier fit excluding feature extraction; the LSTM/DistilBERT training loop). The apples-to-apples "time to learn the weights".
- **`end_to_end_seconds`** — text cleaning, feature extraction or tokenization, and model fitting. For all three families, the timer stops once the model is trained and **excludes test-set inference**. The LSTM and DistilBERT times include encoding the test set. The classical times exclude vectorizing it.

(The transformer's `end_to_end_seconds` excludes the one-time model/tokenizer download.)

![Accuracy and F1 by model on the IMDB sentiment benchmark](docs/assets/comparison.png)

### Classical and LSTM — 4,000 reviews per split

These four models share one fixed split (train = 4,000, validation = 400, test = 4,000) and are directly comparable. The official IMDB test split is held out. Duplicate texts in the original data are retained, and 123 distinct texts appear in both the full official train and test splits.

```bash
uv run python examples/run_benchmark.py --models classical,lstm --sample-size 4000
```

| model | family | accuracy | precision | recall | f1 | fit_seconds | end_to_end_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logreg | classical | 0.8580 | 0.8429 | 0.8800 | 0.8611 | 0.02 | 0.79 |
| linear_svm | classical | 0.8545 | 0.8465 | 0.8660 | 0.8562 | 0.01 | 0.78 |
| naive_bayes | classical | 0.8395 | 0.8593 | 0.8120 | 0.8350 | 0.00 | 0.77 |
| lstm | lstm | 0.6670 | 0.6853 | 0.6175 | 0.6497 | 39.09 | 39.91 |

### Transformer — DistilBERT, 1,500 reviews per split, 1 epoch

DistilBERT was run on a smaller subsample (train = 1,500, test = 1,500) for one fine-tuning epoch so it finishes in well under a minute. Because the sample size and epoch budget differ from the classical/LSTM run above, this row is **not** apples-to-apples with that table — compare it qualitatively, not cell-for-cell.

```bash
uv run python examples/run_benchmark.py --models transformer --sample-size 1500
```

| model | family | accuracy | precision | recall | f1 | fit_seconds | end_to_end_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| distilbert-base-uncased | transformer | 0.8473 | 0.8535 | 0.8387 | 0.8460 | 11.67 | 12.03 |

Notes:

- These are subsample numbers and are systematically lower than the full-50k ceiling. On a small subsample the linear TF-IDF baselines are already strong (~0.85 accuracy) and hard to beat — the expected result for this dataset. Negation cues are kept in the vocabulary. Their effect on accuracy was not measured here.
- The from-scratch LSTM still underperforms here (~0.67 accuracy): trained on only 4,000 reviews for 3 epochs it does not see enough data to learn useful sequence structure, and it needs far more data (and epochs) to compete with the linear baselines.
- DistilBERT reaches ~0.85 accuracy from just 1,500 reviews and a single epoch — strong data efficiency — but at this tiny, single-epoch budget it does not yet pull clear of the classical baselines. With the full dataset, more epochs, and a GPU it is expected to be the strongest model; that full run is out of scope for a CPU/MPS demo here.
- For the classical models, `fit_seconds` is about 20 milliseconds or less (a linear solve over a sparse matrix), and text cleaning accounts for most of `end_to_end_seconds`. The LSTM's cost is the training loop itself. This is exactly the accuracy-versus-compute tradeoff the benchmark is built to surface.

## Dataset

[IMDB Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011): 50,000 highly polar movie reviews, 25,000 for training and 25,000 for testing, balanced 50/50 between positive and negative sentiment.

The data is fetched at runtime via `datasets.load_dataset("stanfordnlp/imdb")` (the canonical Hub repo id; the bare `"imdb"` alias was retired in `datasets` 5) and cached locally under `data/`. It is **not** vendored into this repository. The dataset is publicly distributed for research use; please cite Maas et al. (2011) if you use it.

## References

1. Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. 2011. Learning Word Vectors for Sentiment Analysis. In *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies*, pages 142–150. https://aclanthology.org/P11-1015/
2. Victor Sanh, Lysandre Debut, Julien Chaumond, and Thomas Wolf. 2019. DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. In *5th Workshop on Energy Efficient Machine Learning and Cognitive Computing (NeurIPS 2019)*. arXiv:1910.01108. https://arxiv.org/abs/1910.01108
3. Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort, et al. 2011. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12:2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html
4. Thomas Wolf, Lysandre Debut, Victor Sanh, et al. 2020. Transformers: State-of-the-Art Natural Language Processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pages 38–45. https://aclanthology.org/2020.emnlp-demos.6/

## Citation

If you use this benchmark, please cite it via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{alnuaimi2026sentiment,
  author  = {Alnuaimi, Khaled},
  title   = {Sentiment Analysis Benchmark on IMDB},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/khshalnuaimi/sentiment-analysis-benchmark}
}
```

## License

MIT. See [`LICENSE`](LICENSE).
