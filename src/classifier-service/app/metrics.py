"""Prometheus collectors for the classifier service (Requirements 7 and 8).

All collectors are declared on a caller-supplied CollectorRegistry, so tests can use
an isolated registry per test instead of the global default one.
"""

from collections.abc import Iterable

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

# 10 ms up to 60 s: covers CPU inference of a full microbatch and the default
# 200 ms batch window (Requirements 7.9, 8.3).
LATENCY_BUCKETS: tuple[float, ...] = (
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0,
)

# Top-label scores lie in 0..1.
SCORE_BUCKETS: tuple[float, ...] = (
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0,
)

BATCH_TRIGGER_REASONS: tuple[str, ...] = ("size", "timeout")
REJECTION_REASONS: tuple[str, ...] = ("queue_full", "timeout")

_MAX_LINEAR_BATCH_BUCKETS = 64


def batch_size_buckets(max_batch_size: int) -> tuple[float, ...]:
    """Bucket upper bounds that cover 1..max_batch_size.

    One bucket per size for small batches; powers of two plus max_batch_size
    for large ones, to keep the series count bounded.
    """
    if max_batch_size < 1:
        raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
    if max_batch_size <= _MAX_LINEAR_BATCH_BUCKETS:
        return tuple(float(n) for n in range(1, max_batch_size + 1))
    bounds = {float(max_batch_size)}
    n = 1
    while n < max_batch_size:
        bounds.add(float(n))
        n *= 2
    return tuple(sorted(bounds))


class Metrics:
    """Declares every Prometheus collector the service exposes."""

    def __init__(self, registry: CollectorRegistry, max_batch_size: int = 8) -> None:
        self.registry = registry

        # --- Requirement 7 ---
        self.comments_classified_total = Counter(
            "comments_classified_total",
            "Comments classified successfully.",
            registry=registry,
        )
        self.batches_processed_total = Counter(
            "batches_processed_total",
            "Microbatches processed by the inference engine.",
            registry=registry,
        )
        self.batch_size = Histogram(
            "batch_size",
            "Number of comments in each processed microbatch.",
            buckets=batch_size_buckets(max_batch_size),
            registry=registry,
        )
        self.batch_inference_duration_seconds = Histogram(
            "batch_inference_duration_seconds",
            "Duration of each inference engine call on a microbatch.",
            buckets=LATENCY_BUCKETS,
            registry=registry,
        )
        self.batch_wait_time_seconds = Histogram(
            "batch_wait_time_seconds",
            "Time from comment submission to the start of inference of its microbatch.",
            buckets=LATENCY_BUCKETS,
            registry=registry,
        )
        self.microbatch_queue_size = Gauge(
            "microbatch_queue_size",
            "Current number of queued comments.",
            registry=registry,
        )
        self.comments_classified_by_label_total = Counter(
            "comments_classified_by_label_total",
            "Comments classified, by assigned label.",
            ["label"],
            registry=registry,
        )

        # --- Requirement 8 ---
        self.batch_trigger_total = Counter(
            "batch_trigger_total",
            "Dispatched microbatches, by trigger reason (size or timeout).",
            ["reason"],
            registry=registry,
        )
        self.http_requests_total = Counter(
            "http_requests_total",
            "Requests to /classify, by endpoint and HTTP status.",
            ["endpoint", "status"],
            registry=registry,
        )
        self.http_request_duration_seconds = Histogram(
            "http_request_duration_seconds",
            "End-to-end latency of requests to /classify.",
            ["endpoint"],
            buckets=LATENCY_BUCKETS,
            registry=registry,
        )
        self.http_requests_in_flight = Gauge(
            "http_requests_in_flight",
            "Number of /classify requests currently being handled.",
            registry=registry,
        )
        self.requests_rejected_total = Counter(
            "requests_rejected_total",
            "Requests rejected with HTTP 429 (queue_full) or HTTP 504 (timeout).",
            ["reason"],
            registry=registry,
        )
        self.inference_errors_total = Counter(
            "inference_errors_total",
            "Microbatches whose inference failed.",
            registry=registry,
        )
        self.model_loaded = Gauge(
            "model_loaded",
            "1 while the model is loaded, 0 otherwise.",
            registry=registry,
        )
        self.classification_score = Histogram(
            "classification_score",
            "Top-label score of each classified comment.",
            buckets=SCORE_BUCKETS,
            registry=registry,
        )

    def init_series(self, labels: Iterable[str]) -> None:
        """Create zero-valued series so they are exposed before the first event."""
        for label in labels:
            self.comments_classified_by_label_total.labels(label=label).inc(0)
        for reason in BATCH_TRIGGER_REASONS:
            self.batch_trigger_total.labels(reason=reason).inc(0)
        for reason in REJECTION_REASONS:
            self.requests_rejected_total.labels(reason=reason).inc(0)
        self.model_loaded.set(0)
