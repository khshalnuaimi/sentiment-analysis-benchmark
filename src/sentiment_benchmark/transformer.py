"""Optional DistilBERT fine-tuning, the strong transformer baseline.

This is the most compute-hungry model in the benchmark and is gated behind both
the ``nlp`` extra and an explicit opt-in (``--models transformer`` on the CLI). On
a small subsample it fine-tunes in a few minutes on CPU; for the full 50k reviews,
use a GPU (CUDA or Apple Silicon MPS) and a larger subsample/epoch budget.

Unlike the classical and LSTM paths, the text is *not* run through
:func:`~sentiment_benchmark.preprocess.clean_text`. DistilBERT's WordPiece tokenizer
expects raw, cased text with intact punctuation and adds its own special tokens, so
hand cleaning would discard signal the model was pretrained to use. The tokenizer is
the transformer's preprocessing.

A small custom training loop is used rather than ``transformers.Trainer`` to keep
the dependency surface and behaviour stable across ``transformers`` versions.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from .data import DEFAULT_SEED, DatasetSplits
from .evaluate import ModelResult, compute_metrics

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

_DEFAULT_MODEL = "distilbert-base-uncased"


def _require_nlp_extra() -> None:
    """Raise an actionable ImportError if torch or transformers is missing.

    Both are imported lazily inside :func:`train_transformer`, so a core-only
    install can still import the package; this turns a missing ``nlp`` extra into
    a clear, actionable message at call time rather than a deep ImportError.
    """
    import importlib.util

    missing = [
        name
        for name in ("torch", "transformers")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise ImportError(
            "the 'transformer' family needs the optional 'nlp' extra "
            f"(missing: {', '.join(missing)}); "
            "install it with `uv sync --extra nlp`"
        )


def train_transformer(
    splits: DatasetSplits,
    *,
    model_name: str = _DEFAULT_MODEL,
    max_len: int = 256,
    epochs: int = 1,
    batch_size: int = 16,
    lr: float = 5e-5,
    seed: int = DEFAULT_SEED,
    device: str | None = None,
) -> ModelResult:
    """Fine-tune DistilBERT for binary sentiment and evaluate on the test split.

    Parameters
    ----------
    splits:
        The shared train/validation/test split.
    model_name:
        A HuggingFace sequence-classification checkpoint; defaults to
        ``distilbert-base-uncased``.
    max_len:
        Maximum token sequence length (longer reviews are truncated).
    epochs, batch_size, lr:
        Optimization controls (AdamW optimizer, cross-entropy via the model head).
    seed:
        Seed for torch, used to make fine-tuning reproducible on a fixed device.
    device:
        ``"cpu"``, ``"cuda"``, ``"mps"``, or ``None`` to auto-select.

    Returns
    -------
    ModelResult
        DistilBERT's test-set metrics and timings (fine-tuning and end-to-end).

    Notes
    -----
    Defaults target a fast, CPU-completable subsample run. For the full dataset,
    raise ``epochs`` to 2-3, increase the sample size, and run on a GPU.

    Raises
    ------
    ImportError
        If the optional ``nlp`` extra (torch + transformers) is not installed.
    """
    _require_nlp_extra()

    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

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

    # End-to-end timing starts at tokenization, the transformer's preprocessing
    # step, so it is comparable with the classical/LSTM "clean + encode + fit".
    # Model/tokenizer download is excluded: it is a one-time cache fill, not part
    # of training, and would otherwise dominate a first run.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    ).to(torch_device)

    def encode(texts: list[str]) -> dict[str, torch.Tensor]:
        return tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )

    end_to_end_start = time.perf_counter()
    train_enc = encode(splits.train_texts)
    test_enc = encode(splits.test_texts)
    y_train = torch.tensor(splits.train_labels, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(
            train_enc["input_ids"],
            train_enc["attention_mask"],
            y_train,
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # ``fit_seconds`` covers the fine-tuning loop only (no tokenization),
    # comparable across model families.
    fit_start = time.perf_counter()
    model.train()
    for _epoch in range(epochs):
        for input_ids, attention_mask, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids.to(torch_device),
                attention_mask=attention_mask.to(torch_device),
                labels=labels.to(torch_device),
            )
            outputs.loss.backward()
            optimizer.step()
    fit_seconds = time.perf_counter() - fit_start

    # end_to_end stops here — tokenization (train + test) + fine-tune, excluding
    # the test inference forward pass — so the boundary matches the classical and
    # LSTM families. Test tokenization is cheap relative to the eval loop; this
    # makes the column slightly conservative rather than under-reported.
    end_to_end_seconds = time.perf_counter() - end_to_end_start

    model.eval()
    preds: list[int] = []
    eval_loader = DataLoader(
        TensorDataset(test_enc["input_ids"], test_enc["attention_mask"]),
        batch_size=batch_size,
        shuffle=False,
    )
    with torch.no_grad():
        for input_ids, attention_mask in eval_loader:
            logits = model(
                input_ids=input_ids.to(torch_device),
                attention_mask=attention_mask.to(torch_device),
            ).logits
            preds.extend(logits.argmax(dim=1).cpu().tolist())

    metrics = compute_metrics(splits.test_labels, np.asarray(preds))
    return ModelResult(
        name=model_name,
        family="transformer",
        fit_seconds=fit_seconds,
        end_to_end_seconds=end_to_end_seconds,
        extra={"device": device, "epochs": epochs, "max_len": max_len},
        **metrics,
    )
