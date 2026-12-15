"""What an utterance is about, by meaning: a second opinion beside live assist's phrase rules.

``topic_examples.json`` holds example utterances per topic, with hard negatives under ``other``
(identity answers, small talk, closing the account, travel, acting for someone else). At load they
are embedded with the MiniLM encoder the document index already holds, and a small logistic head is
fitted on top (numpy, deterministic, well under a second). Per utterance: one encoder pass and one
matrix product.

    topics = topic_model(doc_index())   # None when the embedding model isn't available
    topics.scores("somebody's been shopping with my card")   # {"dispute": 0.9, ...}, sums to 1

Input is masked text; mask tokens are read as ``rag.unmask`` does. Nothing leaves this computer.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
from loguru import logger

from .rag import unmask

EXAMPLES = Path(__file__).parent / "topic_examples.json"
#: a word or two ("Yes, please.") says too little on its own; the call's topic carries on
MIN_WORDS = 3
#: chosen by 10-fold cross-validation over the examples, against kNN and a ridge head
L2, STEPS, RATE, MOMENTUM = 1e-4, 400, 0.5, 0.9


def load_examples(path: str | Path = EXAMPLES) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text())


def _softmax(z: np.ndarray) -> np.ndarray:
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def fit_head(x: np.ndarray, y: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial logistic regression, classes weighted equally -> (weights, bias)."""
    share = 1.0 / (n * np.bincount(y, minlength=n))[y]
    target = np.eye(n)[y]
    w, b = np.zeros((x.shape[1], n)), np.zeros(n)
    mw, mb = np.zeros_like(w), np.zeros_like(b)
    for _ in range(STEPS):
        g = (_softmax(x @ w + b) - target) * share[:, None]
        mw = MOMENTUM * mw + x.T @ g + L2 * w
        mb = MOMENTUM * mb + g.sum(axis=0)
        w -= RATE * mw
        b -= RATE * mb
    return w, b


class TopicModel:
    """``embedder`` is ``DocIndex.embedder``: shared, never loaded a second time."""

    def __init__(self, embedder, examples: dict[str, list[str]] | None = None):
        self.embedder = embedder
        examples = examples or load_examples()
        self.topics = list(examples)
        texts = [t for k in self.topics for t in examples[k]]
        y = np.array([i for i, k in enumerate(self.topics) for _ in examples[k]])
        # one at a time, as at run time: the int8 model's output shifts a little with padding
        self.w, self.b = fit_head(embedder.embed(texts, batch=1), y, len(self.topics))

    def scores(self, text: str) -> dict[str, float] | None:
        """Topic -> probability, or ``None`` when there is too little to go on."""
        q = unmask(text or "")
        if len(q.split()) < MIN_WORDS:
            return None
        p = _softmax(self.embedder.embed([q]) @ self.w + self.b)[0]
        return {t: float(v) for t, v in zip(self.topics, p)}


_shared: TopicModel | None = None
_lock = threading.Lock()


def topic_model(index) -> TopicModel | None:
    """The process's topic model on ``index``'s encoder (a ``DocIndex``), fitted on first use.
    ``None`` when there is no index, it fell back to keywords, or the fit fails."""
    global _shared
    embedder = getattr(index, "embedder", None)
    if embedder is None:
        return None
    with _lock:
        if _shared is None or _shared.embedder is not embedder:
            try:
                _shared = TopicModel(embedder)
            except Exception as e:  # noqa: BLE001 - live assist still has its rules
                logger.warning(f"topics: no topic model ({e.__class__.__name__}: {e}); rules only")
                return None
        return _shared
