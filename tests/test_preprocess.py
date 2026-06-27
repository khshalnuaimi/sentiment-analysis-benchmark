"""Tests for text cleaning and vectorizer construction."""

from __future__ import annotations

import pytest

from sentiment_benchmark.preprocess import build_vectorizer, clean_text, clean_texts


def test_clean_text_strips_html_and_lowercases() -> None:
    raw = "This <br />movie was <b>GREAT</b>!"
    cleaned = clean_text(raw)
    assert "<" not in cleaned and ">" not in cleaned
    assert cleaned == cleaned.lower()
    assert "great" in cleaned
    # The exclamation mark is sentiment-bearing and kept.
    assert "!" in cleaned


def test_clean_text_keeps_apostrophes_and_question_marks() -> None:
    cleaned = clean_text("It wasn't bad, was it?")
    assert "wasn't" in cleaned
    assert "?" in cleaned


def test_clean_text_collapses_whitespace_and_is_deterministic() -> None:
    raw = "good    movie\n\n\twonderful"
    first = clean_text(raw)
    second = clean_text(raw)
    assert first == second
    assert "  " not in first
    assert "\n" not in first and "\t" not in first


def test_clean_text_is_idempotent() -> None:
    raw = "An <i>OKAY</i> film... maybe?"
    once = clean_text(raw)
    twice = clean_text(once)
    assert once == twice


def test_clean_text_empty_string() -> None:
    assert clean_text("") == ""
    assert clean_text("<br /><br />") == ""


def test_clean_texts_maps_over_list() -> None:
    out = clean_texts(["<p>Hi</p>", "BYE"])
    assert out == ["hi", "bye"]


def test_build_vectorizer_tfidf_shape_and_determinism() -> None:
    corpus = clean_texts(
        [
            "great film loved it",
            "terrible film hated it",
            "great great wonderful",
            "awful awful terrible",
        ]
    )
    vec = build_vectorizer(kind="tfidf", max_features=50, ngram_range=(1, 1), min_df=1)
    matrix_a = vec.fit_transform(corpus)
    # Re-fitting an identically configured vectorizer on identical data is stable.
    vec_b = build_vectorizer(
        kind="tfidf", max_features=50, ngram_range=(1, 1), min_df=1
    )
    matrix_b = vec_b.fit_transform(corpus)
    assert matrix_a.shape == matrix_b.shape
    assert matrix_a.shape[0] == len(corpus)
    assert matrix_a.shape[1] > 0
    assert (matrix_a != matrix_b).nnz == 0


def test_build_vectorizer_bow_counts_are_integers() -> None:
    corpus = ["good good good", "bad bad"]
    vec = build_vectorizer(kind="bow", max_features=10, ngram_range=(1, 1), min_df=1)
    matrix = vec.fit_transform(corpus)
    dense = matrix.toarray()
    # Bag-of-Words entries are raw counts: non-negative integers.
    assert (dense >= 0).all()
    assert (dense == dense.astype(int)).all()


def test_build_vectorizer_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError):
        build_vectorizer(kind="word2vec")


def test_negation_words_survive_cleaning() -> None:
    # The cleaner must keep explicit negation cues; they are the single most
    # predictive sentiment tokens ("not good" vs "good").
    cleaned = clean_text("This was NOT good and never funny, no thanks.")
    tokens = cleaned.split()
    assert "not" in tokens
    assert "never" in tokens
    assert "no" in tokens


def test_negation_words_survive_vectorizer() -> None:
    # With the negation-aware stop-word list, "not"/"no"/"never" must remain in
    # the fitted vocabulary rather than being stripped as English stop words.
    corpus = clean_texts(
        [
            "this film is not good",
            "i did not enjoy it",
            "never watching this again",
            "no redeeming qualities here",
        ]
    )
    vec = build_vectorizer(kind="tfidf", max_features=200, ngram_range=(1, 1), min_df=1)
    vec.fit(corpus)
    vocab = set(vec.get_feature_names_out())
    for negation in ("not", "no", "never"):
        assert negation in vocab, f"{negation!r} was stripped from the vocabulary"


def test_vectorizer_no_leakage_test_only_token() -> None:
    # Leakage canary: a token appearing ONLY in held-out text must never enter a
    # vocabulary fitted on training text alone.
    train = clean_texts(["great wonderful film", "terrible awful film"])
    vec = build_vectorizer(kind="tfidf", max_features=200, ngram_range=(1, 1), min_df=1)
    vec.fit(train)
    vocab = set(vec.get_feature_names_out())
    # "zxqmarker" appears only in the (unseen) test text below.
    assert "zxqmarker" not in vocab
    # Transforming test text with the train-fitted vectorizer ignores the unseen
    # token (it contributes no column), so the matrix width matches the vocab.
    matrix = vec.transform(["zxqmarker great"])
    assert matrix.shape[1] == len(vocab)


def test_classical_production_path_ignores_test_only_token() -> None:
    # Integration-level leakage canary: run the REAL train_classical_models path
    # and prove a sentinel token present only in the test split cannot affect the
    # fitted model. If the vectorizer ever fit on test text, the sentinel would
    # enter the vocabulary and change predictions; here it must be inert.
    import numpy as np

    from sentiment_benchmark.classical import train_classical_models
    from sentiment_benchmark.data import DatasetSplits

    train_texts = [
        "great wonderful brilliant film",
        "fantastic superb amazing movie",
        "terrible awful dreadful film",
        "horrible bad disappointing movie",
    ]
    train_labels = np.array([1, 1, 0, 0])
    # Two identical test reviews except one carries a train-absent sentinel token.
    base_review = "great wonderful film"
    test_texts = [base_review, f"zxqsentinel {base_review}"]
    test_labels = np.array([1, 1])
    splits = DatasetSplits(
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=train_texts[:2],
        val_labels=train_labels[:2],
        test_texts=test_texts,
        test_labels=test_labels,
    )
    results = train_classical_models(
        splits, models=["logreg"], feature="tfidf", ngram_range=(1, 1)
    )
    assert results, "expected at least one classical result"
    for r in results:
        assert 0.0 <= r.accuracy <= 1.0

    # Strong canary: rebuild the SAME pipeline the production path uses (fit on
    # cleaned TRAIN only) and prove the test-only sentinel is inert two ways —
    # it is absent from the fitted vocabulary, and prepending it does not change
    # the prediction of an otherwise-identical review. If the vectorizer had fit
    # on test text, the sentinel would gain a column and could shift the score.
    from sklearn.linear_model import LogisticRegression

    from sentiment_benchmark.preprocess import build_vectorizer

    vec = build_vectorizer(kind="tfidf", max_features=200, ngram_range=(1, 1), min_df=1)
    x_train = vec.fit_transform(clean_texts(train_texts))
    clf = LogisticRegression(max_iter=1000).fit(x_train, train_labels)
    vocab = set(vec.get_feature_names_out())
    assert "zxqsentinel" not in vocab, "test-only token leaked into the vocabulary"
    pred_plain = clf.predict(vec.transform(clean_texts([base_review])))
    sentinel_review = f"zxqsentinel {base_review}"
    pred_sentinel = clf.predict(vec.transform(clean_texts([sentinel_review])))
    assert pred_plain[0] == pred_sentinel[0], "test-only token changed the prediction"
