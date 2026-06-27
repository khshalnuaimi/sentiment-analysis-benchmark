"""Tests for the LSTM vocabulary: trained on train text only, no leakage.

These exercise the pure-Python vocabulary builder and encoder directly, so they
run without the optional ``nlp`` extra (no torch needed): the leakage property is
a property of the vocabulary, not of the network.
"""

from __future__ import annotations

from sentiment_benchmark.lstm import _UNK_ID, _build_vocab


def test_vocab_built_from_train_only_maps_test_token_to_unk() -> None:
    # The vocabulary is built from training text alone; a token that appears only
    # in held-out text is out-of-vocabulary and must encode to the UNK id.
    train = ["great wonderful film", "terrible awful film", "great great film"]
    vocab = _build_vocab(train, max_vocab=100, min_freq=1)

    # A token seen in training is a real id (>= 2, since 0/1 are PAD/UNK).
    assert vocab.stoi["film"] >= 2
    # A token that never appeared in training is absent from the mapping...
    assert "zxqmarker" not in vocab.stoi
    # ...and encoding a test-only token yields UNK, never a leaked real id.
    encoded = vocab.encode(["zxqmarker", "film"], max_len=4)
    assert encoded[0] == _UNK_ID
    assert encoded[1] == vocab.stoi["film"]


def test_vocab_respects_min_freq() -> None:
    # ``min_freq`` filters rare tokens; a token below the threshold is OOV.
    train = ["common common common rare"]
    vocab = _build_vocab(train, max_vocab=100, min_freq=2)
    assert "common" in vocab.stoi
    assert "rare" not in vocab.stoi
    assert vocab.encode(["rare"], max_len=1)[0] == _UNK_ID
