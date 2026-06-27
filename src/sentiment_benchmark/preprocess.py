"""Text cleaning and feature extraction for the classical and LSTM models.

A single cleaning function, :func:`clean_text`, is applied consistently to every
classical and deep-learning model so feature differences come from the model, not
the preprocessing. The transformer path deliberately bypasses this: subword
tokenizers (e.g. DistilBERT's WordPiece) are trained on raw text and rely on
the model's own special tokens, so aggressive cleaning would hurt rather than
help. See ``transformer.py`` for that path.

The classical vectorizer uses a *negation-aware* stop-word list
(:data:`NEGATION_AWARE_STOP_WORDS`): scikit-learn's English defaults with
negation cues such as "not", "no", and "never" removed, because those tokens are
the most predictive signal for sentiment and the off-the-shelf list would discard
them.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)

# Matches HTML tags such as the ``<br />`` line breaks that pepper IMDB reviews.
_HTML_TAG_RE = re.compile(r"<[^>]+>")
# Collapses any run of whitespace (including the newlines left by stripped tags).
_WHITESPACE_RE = re.compile(r"\s+")
# Keeps letters, digits, and a few sentiment-bearing punctuation marks; drops the rest.
_NON_TOKEN_RE = re.compile(r"[^a-z0-9'!? ]+")

# Negation cues that scikit-learn's built-in English list would discard. These are
# the single most predictive tokens for sentiment ("not good" vs "good"), so we
# keep them in the vocabulary by removing them from the stop-word set. These are
# whole-word cues; contraction suffixes like "n't" are not listed because the
# default scikit-learn tokenizer splits on punctuation and drops the apostrophe,
# so "wasn't" tokenizes to "wasn" + "t" and "n't" never becomes a feature.
_NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "nor",
        "not",
        "never",
        "none",
        "nobody",
        "nothing",
        "nowhere",
        "neither",
        "cannot",
        "without",
    }
)

# The classical vectorizer's stop-word list: scikit-learn's English defaults with
# every negation cue removed so "not", "no", "never", etc. stay in the vocabulary.
# A plain list (not a set) keeps a stable, deterministic vectorizer vocabulary.
NEGATION_AWARE_STOP_WORDS: list[str] = sorted(
    ENGLISH_STOP_WORDS - _NEGATION_WORDS
)


def clean_text(text: str) -> str:
    """Normalize a raw review into the canonical cleaned form.

    Steps, in order: strip HTML tags, lowercase, replace characters that are not
    letters/digits/apostrophes/``!``/``?`` with spaces, then collapse whitespace.
    Apostrophes are kept so contractions stay intact; ``!`` and ``?`` are kept
    because they carry sentiment. The function is deterministic and idempotent.

    Parameters
    ----------
    text:
        A raw review string.

    Returns
    -------
    str
        The cleaned, lowercased review.
    """
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.lower()
    text = _NON_TOKEN_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def clean_texts(texts: list[str]) -> list[str]:
    """Apply :func:`clean_text` to a list of reviews."""
    return [clean_text(t) for t in texts]


def build_vectorizer(
    kind: str = "tfidf",
    max_features: int = 20_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
) -> CountVectorizer | TfidfVectorizer:
    """Construct a Bag-of-Words or TF-IDF vectorizer for the classical models.

    Parameters
    ----------
    kind:
        ``"bow"`` for raw term counts
        (:class:`~sklearn.feature_extraction.text.CountVectorizer`) or
        ``"tfidf"`` for TF-IDF weighting
        (:class:`~sklearn.feature_extraction.text.TfidfVectorizer`).
    max_features:
        Vocabulary cap, keeping the most frequent terms.
    ngram_range:
        The ``(min_n, max_n)`` range of word n-grams to extract.
    min_df:
        Minimum document frequency for a term to enter the vocabulary.

    Returns
    -------
    CountVectorizer | TfidfVectorizer
        An unfitted vectorizer. The text is assumed to be pre-cleaned via
        :func:`clean_text`, so no further lowercasing is requested here.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"bow"`` or ``"tfidf"``.
    """
    if kind not in {"bow", "tfidf"}:
        raise ValueError(f"kind must be 'bow' or 'tfidf', got {kind!r}")

    common = {
        "max_features": max_features,
        "ngram_range": ngram_range,
        "min_df": min_df,
        # Text arrives pre-cleaned and lowercased; keep the vectorizer a no-op
        # on casing to avoid double work and surprises.
        "lowercase": False,
        # Use scikit-learn's English stop words *minus* negation cues. The default
        # ``"english"`` list strips "not"/"no"/"never"/..., which are the most
        # predictive tokens for sentiment; dropping them destroys signal. See
        # ``NEGATION_AWARE_STOP_WORDS`` above.
        "stop_words": NEGATION_AWARE_STOP_WORDS,
    }
    if kind == "bow":
        return CountVectorizer(**common)
    return TfidfVectorizer(**common)
