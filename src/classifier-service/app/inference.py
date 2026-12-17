"""Inference engine abstraction.

The scheduler depends only on the ``ClassifierEngine`` protocol, so the real
Hugging Face engine can be replaced by ``FakeClassifierEngine`` in tests.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any, Protocol, Sequence, runtime_checkable

DEFAULT_MODEL_NAME = "facebook/bart-large-mnli"


@runtime_checkable
class ClassifierEngine(Protocol):
    def classify_batch(self, comments: list[str]) -> list[tuple[str, float]]:
        """Return (top_label, top_score) for each comment, in input order."""
        ...


class HFClassifierEngine:
    """Zero-shot classifier backed by a Hugging Face pipeline.

    The model is loaded once in the constructor. ``transformers`` is imported
    lazily so that importing this module does not require it (or torch).
    """

    def __init__(self, labels: Sequence[str], model_name: str = DEFAULT_MODEL_NAME) -> None:
        from transformers import pipeline  # lazy: heavy import

        self.labels = list(labels)
        self.model_name = model_name
        self._pipeline = pipeline("zero-shot-classification", model=model_name)

    def classify_batch(self, comments: list[str]) -> list[tuple[str, float]]:
        if not comments:
            return []
        outputs: Any = self._pipeline(list(comments), candidate_labels=self.labels)
        if isinstance(outputs, dict):  # single-input shape
            outputs = [outputs]
        # The pipeline sorts labels by descending score, so index 0 is the top.
        return [(out["labels"][0], float(out["scores"][0])) for out in outputs]


DEFAULT_FAKE_LABELS = (
    "praise",
    "criticism",
    "question",
    "spam",
    "offensive",
    "neutral",
)


class FakeClassifierEngine:
    """Deterministic test double.

    Label and score derive from a SHA-256 hash of the comment text, so a
    comment always gets the same result regardless of batching.

    Test hooks:
      * ``calls``: list of the batches (lists of comments) received.
      * ``fail_with`` / ``fail_next(n, exc)``: injected failures.
      * ``delay_s``: sleep inside ``classify_batch``.
      * ``concurrent_calls`` / ``max_concurrent_calls``: concurrency tracking.
    """

    def __init__(
        self,
        labels: Sequence[str] = DEFAULT_FAKE_LABELS,
        delay_s: float = 0.0,
        fail_with: Exception | None = None,
    ) -> None:
        if not labels:
            raise ValueError("labels must not be empty")
        self.labels = list(labels)
        self.delay_s = delay_s
        self.fail_with = fail_with  # raised on every call while set
        self.calls: list[list[str]] = []
        self.concurrent_calls = 0
        self.max_concurrent_calls = 0
        self._failures_remaining = 0
        self._next_failure: Exception | None = None
        self._lock = threading.Lock()

    def fail_next(self, times: int = 1, exc: Exception | None = None) -> None:
        """Make the next ``times`` calls raise ``exc``."""
        with self._lock:
            self._failures_remaining = times
            self._next_failure = exc or RuntimeError("injected inference failure")

    def result_for(self, comment: str) -> tuple[str, float]:
        """The deterministic result for a single comment."""
        digest = hashlib.sha256(comment.encode("utf-8")).digest()
        label = self.labels[int.from_bytes(digest[:4], "big") % len(self.labels)]
        score = int.from_bytes(digest[4:8], "big") / 0xFFFFFFFF
        return label, score

    def classify_batch(self, comments: list[str]) -> list[tuple[str, float]]:
        with self._lock:
            self.calls.append(list(comments))
            self.concurrent_calls += 1
            self.max_concurrent_calls = max(self.max_concurrent_calls, self.concurrent_calls)
            failure = self.fail_with
            if failure is None and self._failures_remaining > 0:
                self._failures_remaining -= 1
                failure = self._next_failure
        try:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            if failure is not None:
                raise failure
            return [self.result_for(c) for c in comments]
        finally:
            with self._lock:
                self.concurrent_calls -= 1
