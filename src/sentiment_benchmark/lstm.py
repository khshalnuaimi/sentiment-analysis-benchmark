"""A small, from-scratch PyTorch LSTM text classifier.

The pipeline is deliberately self-contained and CPU-trainable on a subsample:

1. Build a frequency-capped vocabulary from the cleaned training text.
2. Encode each review as a fixed-length sequence of token ids (pad/truncate).
3. ``embedding -> LSTM -> last hidden state -> linear`` produces two logits.

``torch`` is imported lazily inside the functions so the package still imports in
a core-only install; install the ``nlp`` extra to use this module.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .data import DEFAULT_SEED, DatasetSplits
from .evaluate import ModelResult, compute_metrics
from .preprocess import clean_texts

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch
    from torch import nn

# Reserved vocabulary ids.
_PAD_ID = 0
_UNK_ID = 1


def _require_torch() -> None:
    """Raise an actionable ImportError if the ``nlp`` extra (torch) is missing.

    ``torch`` is imported lazily throughout this module, so a core-only install
    can import the package; this surfaces the missing dependency as a clear,
    actionable message at call time rather than a deep ImportError from inside
    the training loop.
    """
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        raise ImportError(
            "the 'lstm' family needs the optional 'nlp' extra (PyTorch); "
            "install it with `uv sync --extra nlp`"
        )


@dataclass(frozen=True)
class _Vocab:
    """Token-to-id mapping with reserved pad/unknown slots."""

    stoi: dict[str, int]

    @property
    def size(self) -> int:
        return len(self.stoi) + 2  # +2 for PAD and UNK

    def encode(self, tokens: list[str], max_len: int) -> list[int]:
        """Map tokens to ids, then pad/truncate to ``max_len``."""
        ids = [self.stoi.get(tok, _UNK_ID) for tok in tokens[:max_len]]
        if len(ids) < max_len:
            ids = ids + [_PAD_ID] * (max_len - len(ids))
        return ids


def _build_vocab(texts: list[str], max_vocab: int, min_freq: int) -> _Vocab:
    """Build a vocabulary from cleaned text, keeping the most frequent tokens."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(text.split())
    # Reserve ids 0 (PAD) and 1 (UNK); real tokens start at id 2.
    stoi: dict[str, int] = {}
    for token, freq in counter.most_common():
        if freq < min_freq:
            break
        if len(stoi) >= max_vocab:
            break
        stoi[token] = len(stoi) + 2
    return _Vocab(stoi=stoi)


def _encode_corpus(
    texts: list[str], vocab: _Vocab, max_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a corpus to padded id sequences plus true (pre-pad) lengths.

    Returns ``(ids, lengths)`` where ``ids`` is ``(n, max_len)`` and ``lengths``
    is ``(n,)`` holding the number of real (non-pad) tokens in each row, clamped
    to ``>= 1`` so empty reviews still pack. The lengths feed
    ``pack_padded_sequence`` so padding never reaches the LSTM's final state.
    """
    import torch

    encoded = [vocab.encode(text.split(), max_len) for text in texts]
    ids = torch.tensor(encoded, dtype=torch.long)
    # A real-token count per row: tokens before truncation, capped at max_len,
    # floored at 1 (an all-pad row would otherwise be unpackable).
    lengths = torch.tensor(
        [max(1, min(len(text.split()), max_len)) for text in texts],
        dtype=torch.long,
    )
    return ids, lengths


def _make_lstm_module(
    vocab_size: int,
    embed_dim: int,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
) -> nn.Module:
    """Construct the LSTM classifier module.

    Defined as a closure-free factory so the public :class:`LSTMClassifier` symbol
    can be re-exported without importing torch at module load.
    """
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence

    class _LSTMClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(
                vocab_size, embed_dim, padding_idx=_PAD_ID
            )
            self.lstm = nn.LSTM(
                embed_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=True,
            )
            self.dropout = nn.Dropout(dropout)
            # Bidirectional -> concatenate the two final hidden states.
            self.fc = nn.Linear(hidden_dim * 2, 2)

        def forward(
            self, x: torch.Tensor, lengths: torch.Tensor
        ) -> torch.Tensor:
            embedded = self.embedding(x)
            # Pack so the LSTM ignores padding: the final hidden state then comes
            # from each sequence's last *real* token, not from trailing PADs.
            # ``pack_padded_sequence`` needs lengths on CPU.
            packed = pack_padded_sequence(
                embedded,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, _) = self.lstm(packed)
            # hidden: (num_layers * 2, batch, hidden_dim); take the last layer's
            # forward and backward states.
            last_forward = hidden[-2]
            last_backward = hidden[-1]
            combined = torch.cat([last_forward, last_backward], dim=1)
            return self.fc(self.dropout(combined))

    return _LSTMClassifier()


# Public alias: a factory that returns the LSTM module. Documented in the package
# API. Importing torch only happens when this is actually called.
def LSTMClassifier(  # noqa: N802 - intentionally class-like public name
    vocab_size: int,
    embed_dim: int = 64,
    hidden_dim: int = 64,
    num_layers: int = 1,
    dropout: float = 0.3,
) -> nn.Module:
    """Build the bidirectional-LSTM sentiment classifier module.

    Returns a ready-to-train :class:`torch.nn.Module`. Its ``forward`` takes a
    batch of padded token-id sequences ``x`` of shape ``(batch, seq_len)`` and a
    ``lengths`` tensor of shape ``(batch,)`` giving each row's real (pre-pad)
    token count, and returns two logits (negative, positive) per example. The
    lengths drive ``pack_padded_sequence`` so padding never pollutes the final
    hidden state.
    """
    return _make_lstm_module(
        vocab_size, embed_dim, hidden_dim, num_layers, dropout
    )


def train_lstm(
    splits: DatasetSplits,
    *,
    max_vocab: int = 20_000,
    min_freq: int = 2,
    max_len: int = 256,
    embed_dim: int = 64,
    hidden_dim: int = 64,
    num_layers: int = 1,
    dropout: float = 0.3,
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = DEFAULT_SEED,
    device: str | None = None,
) -> ModelResult:
    """Train and evaluate the from-scratch LSTM classifier.

    Hyperparameters default to a small, CPU-friendly configuration suitable for a
    subsample demo. The model is selected on validation loss across epochs and the
    best-validation weights are restored before scoring the test split.

    Parameters
    ----------
    splits:
        The shared train/validation/test split.
    max_vocab, min_freq, max_len:
        Vocabulary and sequence-length controls.
    embed_dim, hidden_dim, num_layers, dropout:
        Model architecture controls.
    epochs, batch_size, lr:
        Optimization controls (Adam optimizer, cross-entropy loss).
    seed:
        Seed for torch, used to make training reproducible on a fixed device.
    device:
        ``"cpu"``, ``"cuda"``, ``"mps"``, or ``None`` to auto-select.

    Returns
    -------
    ModelResult
        The LSTM's test-set metrics and timings (model-fit and end-to-end).

    Raises
    ------
    ImportError
        If the optional ``nlp`` extra (PyTorch) is not installed.
    """
    _require_torch()

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    torch_device = torch.device(device)

    # End-to-end timing starts at cleaning, the first per-family pipeline step.
    end_to_end_start = time.perf_counter()

    train_clean = clean_texts(splits.train_texts)
    val_clean = clean_texts(splits.val_texts)
    test_clean = clean_texts(splits.test_texts)

    vocab = _build_vocab(train_clean, max_vocab=max_vocab, min_freq=min_freq)

    x_train, len_train = _encode_corpus(train_clean, vocab, max_len)
    x_val, len_val = _encode_corpus(val_clean, vocab, max_len)
    x_test, len_test = _encode_corpus(test_clean, vocab, max_len)
    y_train = torch.tensor(splits.train_labels, dtype=torch.long)
    y_val = torch.tensor(splits.val_labels, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(x_train, len_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    def _eval_logits(
        ids: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """Run the model over ``ids`` in mini-batches and return CPU logits.

        Batching the val/test forward passes keeps memory bounded instead of
        materializing one giant ``(n, seq_len)`` activation on the full split.
        """
        loader = DataLoader(
            TensorDataset(ids, lengths),
            batch_size=batch_size,
            shuffle=False,
        )
        out: list[torch.Tensor] = []
        model.eval()
        with torch.no_grad():
            for xb, lb in loader:
                logits = model(xb.to(torch_device), lb.to(torch_device))
                out.append(logits.cpu())
        return torch.cat(out, dim=0)

    model = LSTMClassifier(
        vocab_size=vocab.size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    # ``fit_seconds`` covers only the training loop (epochs + per-epoch
    # validation for model selection), comparable across model families.
    fit_start = time.perf_counter()
    for _epoch in range(epochs):
        model.train()
        for xb, lb, yb in train_loader:
            xb = xb.to(torch_device)
            lb = lb.to(torch_device)
            yb = yb.to(torch_device)
            optimizer.zero_grad()
            logits = model(xb, lb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        # Validation pass for model selection, batched to bound memory.
        val_logits = _eval_logits(x_val, len_val)
        val_loss = criterion(val_logits, y_val).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
    fit_seconds = time.perf_counter() - fit_start

    if best_state is not None:
        model.load_state_dict(best_state)

    # end_to_end stops here — clean + encode + fit, excluding test inference.
    # Encoding covers the test set too; the classical times leave that step out.
    end_to_end_seconds = time.perf_counter() - end_to_end_start

    test_logits = _eval_logits(x_test, len_test)
    y_pred = test_logits.argmax(dim=1).numpy()

    metrics = compute_metrics(splits.test_labels, y_pred)
    return ModelResult(
        name="lstm",
        family="lstm",
        fit_seconds=fit_seconds,
        end_to_end_seconds=end_to_end_seconds,
        extra={
            "device": device,
            "epochs": epochs,
            "vocab_size": vocab.size,
            "max_len": max_len,
        },
        **metrics,
    )
