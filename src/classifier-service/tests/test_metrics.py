"""Property tests for app.metrics."""

import asyncio
import string

from hypothesis import HealthCheck, given, settings, strategies as st
from prometheus_client import CollectorRegistry

from app.inference import FakeClassifierEngine
from app.metrics import Metrics
from app.scheduler import MicrobatchScheduler

_label_names = st.text(alphabet=string.ascii_letters + string.digits + "_-", min_size=1, max_size=20)
_label_sets = st.lists(_label_names, min_size=4, max_size=6, unique=True)


# Feature: nlp-microbatching-service, Property 18: Fresh registry exposes every configured label at zero
@settings(max_examples=200)
@given(labels=_label_sets)
def test_fresh_registry_exposes_every_label_at_zero(labels):
    """**Validates: Requirements 7.10**"""
    registry = CollectorRegistry()
    metrics = Metrics(registry)
    metrics.init_series(labels)

    # The Counter's "_total" sample is the per-label value; "_created" is excluded.
    samples = {}
    for family in registry.collect():
        if family.name == "comments_classified_by_label":
            for s in family.samples:
                if s.name == "comments_classified_by_label_total":
                    samples[s.labels["label"]] = s.value

    assert samples == {label: 0.0 for label in labels}
    assert registry.get_sample_value(
        "comments_classified_by_label_total", {"label": "__not_configured__"}
    ) is None


# --------------------------------------------------------------- helpers
# Copied from tests/test_scheduler.py on purpose, to avoid coupling the test modules.

_comment_text = st.text(min_size=1, max_size=40).filter(lambda s: s.strip())


def _sample(registry: CollectorRegistry, name: str, labels: dict | None = None) -> float:
    value = registry.get_sample_value(name, labels or {})
    return 0.0 if value is None else value


# A workload is a sequence of rounds. Each round submits its comments concurrently;
# a failing round makes the engine raise for every batch dispatched during it.
_rounds = st.lists(
    st.tuples(st.lists(_comment_text, min_size=1, max_size=8), st.booleans()),
    min_size=1,
    max_size=6,
)


# Feature: nlp-microbatching-service, Property 14: Counters match observed workload
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=_rounds, max_batch_size=st.integers(min_value=1, max_value=5))
def test_counters_match_observed_workload(rounds, max_batch_size):
    """**Validates: Requirements 7.2, 7.3, 8.1**"""

    async def scenario():
        engine = FakeClassifierEngine()
        registry = CollectorRegistry()  # fresh registry per example
        metrics = Metrics(registry, max_batch_size=max_batch_size)
        metrics.init_series(engine.labels)
        scheduler = MicrobatchScheduler(
            engine=engine,
            max_batch_size=max_batch_size,
            batch_window_s=0.01,
            max_queue_size=1000,
            executor=None,
            metrics=metrics,
        )
        await scheduler.start()
        try:
            expected_ok = 0
            for comments, fail in rounds:
                engine.fail_with = RuntimeError("boom") if fail else None
                results = await asyncio.gather(
                    *(scheduler.submit(c) for c in comments), return_exceptions=True
                )
                if fail:
                    assert all(isinstance(r, RuntimeError) for r in results)
                else:
                    assert results == [engine.result_for(c) for c in comments]
                    expected_ok += len(comments)
        finally:
            await scheduler.stop()
        return engine, registry, expected_ok

    engine, registry, expected_ok = asyncio.run(scenario())

    n_calls = len(engine.calls)
    assert sum(len(c) for c in engine.calls) == sum(len(c) for c, _ in rounds)

    assert _sample(registry, "comments_classified_total") == expected_ok
    assert _sample(registry, "batches_processed_total") == n_calls
    by_reason = sum(
        _sample(registry, "batch_trigger_total", {"reason": r}) for r in ("size", "timeout")
    )
    assert by_reason == n_calls
    by_label = sum(
        _sample(registry, "comments_classified_by_label_total", {"label": lbl})
        for lbl in engine.labels
    )
    assert by_label == expected_ok


# Feature: nlp-microbatching-service, Property 15: Batch-related histograms are internally consistent
# Driven by successful batches only: the scheduler also observes batch_size,
# batch_inference_duration_seconds and batch_wait_time_seconds for failed batches
# (but not classification_score), so failed batches would break "equals comments classified".
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    rounds=st.lists(st.lists(_comment_text, min_size=1, max_size=8), min_size=1, max_size=6),
    max_batch_size=st.integers(min_value=1, max_value=5),
)
def test_batch_histograms_are_internally_consistent(rounds, max_batch_size):
    """**Validates: Requirements 7.4, 7.5, 7.6, 8.8**"""

    async def scenario():
        engine = FakeClassifierEngine()
        registry = CollectorRegistry()
        metrics = Metrics(registry, max_batch_size=max_batch_size)
        metrics.init_series(engine.labels)
        scheduler = MicrobatchScheduler(
            engine=engine,
            max_batch_size=max_batch_size,
            batch_window_s=0.01,
            max_queue_size=1000,
            executor=None,
            metrics=metrics,
        )
        await scheduler.start()
        try:
            for comments in rounds:
                results = await asyncio.gather(*(scheduler.submit(c) for c in comments))
                assert list(results) == [engine.result_for(c) for c in comments]
        finally:
            await scheduler.stop()
        return engine, registry

    engine, registry = asyncio.run(scenario())

    n_batches = len(engine.calls)
    n_comments = sum(len(c) for c in rounds)
    assert sum(len(c) for c in engine.calls) == n_comments

    assert _sample(registry, "batch_size_count") == n_batches
    assert _sample(registry, "batch_inference_duration_seconds_count") == n_batches
    assert _sample(registry, "batch_size_sum") == n_comments
    assert _sample(registry, "batch_wait_time_seconds_count") == n_comments
    assert _sample(registry, "classification_score_count") == n_comments


# Feature: nlp-microbatching-service, Property 16: Queue gauge returns to zero after drain
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=_rounds, max_batch_size=st.integers(min_value=1, max_value=5))
def test_queue_gauge_returns_to_zero_after_drain(rounds, max_batch_size):
    """**Validates: Requirements 7.7**"""

    async def scenario():
        engine = FakeClassifierEngine()
        registry = CollectorRegistry()
        metrics = Metrics(registry, max_batch_size=max_batch_size)
        metrics.init_series(engine.labels)
        scheduler = MicrobatchScheduler(
            engine=engine,
            max_batch_size=max_batch_size,
            batch_window_s=0.01,
            max_queue_size=1000,
            executor=None,
            metrics=metrics,
        )
        await scheduler.start()
        try:
            for comments, fail in rounds:
                engine.fail_with = RuntimeError("boom") if fail else None
                # All requests complete (successfully or with an error) before gather returns.
                await asyncio.gather(
                    *(scheduler.submit(c) for c in comments), return_exceptions=True
                )
        finally:
            await scheduler.stop()
        return registry

    registry = asyncio.run(scenario())
    assert registry.get_sample_value("microbatch_queue_size") == 0.0


# Feature: nlp-microbatching-service, Property 17: Per-label counters sum to the total
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    labels=_label_sets,
    rounds=_rounds,
    max_batch_size=st.integers(min_value=1, max_value=5),
)
def test_per_label_counters_sum_to_total(labels, rounds, max_batch_size):
    """**Validates: Requirements 7.8**"""
    async def scenario():
        engine = FakeClassifierEngine(labels=labels)
        registry = CollectorRegistry()
        metrics = Metrics(registry, max_batch_size=max_batch_size)
        metrics.init_series(engine.labels)
        scheduler = MicrobatchScheduler(
            engine=engine,
            max_batch_size=max_batch_size,
            batch_window_s=0.01,
            max_queue_size=1000,
            executor=None,
            metrics=metrics,
        )
        await scheduler.start()
        expected: dict[str, int] = {lbl: 0 for lbl in engine.labels}
        try:
            for comments, fail in rounds:
                engine.fail_with = RuntimeError("boom") if fail else None
                await asyncio.gather(
                    *(scheduler.submit(c) for c in comments), return_exceptions=True
                )
                if not fail:
                    for c in comments:
                        expected[engine.result_for(c)[0]] += 1
        finally:
            await scheduler.stop()
        return engine, registry, expected

    engine, registry, expected = asyncio.run(scenario())
    total = _sample(registry, "comments_classified_total")
    per_label = {
        lbl: _sample(registry, "comments_classified_by_label_total", {"label": lbl})
        for lbl in engine.labels
    }
    assert sum(per_label.values()) == total
    assert per_label == {lbl: float(n) for lbl, n in expected.items()}
# --------------------------------------------------------------------------
# Unit tests: metric details (Requirements 7.1, 7.9, 8.3, 8.5-8.7, 14.4, 14.5)
# --------------------------------------------------------------------------
import threading
from contextlib import asynccontextmanager

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

import app.main as main_module
from app.config import Settings
from app.main import create_app


def make_settings(**overrides) -> Settings:
    # Copied from tests/test_api.py on purpose, to avoid coupling the test modules.
    values = {"BATCH_WINDOW_MS": 5, "MAX_COMMENT_LENGTH": 2000}
    values.update(overrides)
    return Settings(**values)


@asynccontextmanager
async def running_client(engine=None, app_settings=None, registry=None):
    # Copied from tests/test_api.py on purpose, to avoid coupling the test modules.
    engine = engine if engine is not None else FakeClassifierEngine()
    registry = registry if registry is not None else CollectorRegistry()
    app = create_app(app_settings or make_settings(), engine, registry)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, app, engine, registry


def _bucket_bounds(registry: CollectorRegistry, name: str) -> list[float]:
    for family in registry.collect():
        if family.name == name:
            return sorted(
                float(s.labels["le"]) for s in family.samples if s.name == f"{name}_bucket"
            )
    raise AssertionError(f"histogram {name} not registered")


# Requirement 7.1: /metrics is valid Prometheus text exposition
async def test_metrics_endpoint_output_parses_as_prometheus_text():
    async with running_client() as (client, _app, _e, _r):
        assert (await client.post("/classify", json={"comment": "hello"})).status_code == 200
        response = await client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    families = {f.name: f for f in text_string_to_metric_families(response.text)}
    expected = {
        "comments_classified", "batches_processed", "batch_size",
        "batch_inference_duration_seconds", "batch_wait_time_seconds",
        "microbatch_queue_size", "comments_classified_by_label", "batch_trigger",
        "http_requests", "http_request_duration_seconds", "http_requests_in_flight",
        "requests_rejected", "inference_errors", "model_loaded", "classification_score",
    }
    assert expected <= set(families), expected - set(families)
    assert families["model_loaded"].samples[0].value == 1.0


# Requirements 7.9, 8.3: latency buckets span 10 ms to 30 s
def test_latency_histogram_buckets_cover_10ms_to_30s():
    registry = CollectorRegistry()
    metrics = Metrics(registry)
    # Labelled histograms expose no buckets until a child series exists.
    metrics.http_request_duration_seconds.labels(endpoint="/classify")
    for name in (
        "batch_inference_duration_seconds",
        "batch_wait_time_seconds",
        "http_request_duration_seconds",
    ):
        bounds = _bucket_bounds(registry, name)
        finite = [b for b in bounds if b != float("inf")]
        assert min(finite) <= 0.01, name
        assert max(finite) >= 30.0, name
        assert bounds[-1] == float("inf")


# Requirement 7.9: batch_size buckets cover 1..Max_Batch_Size
@pytest.mark.parametrize("max_batch_size", [1, 8, 64, 65, 100, 1000])
def test_batch_size_buckets_cover_one_to_max_batch_size(max_batch_size):
    registry = CollectorRegistry()
    Metrics(registry, max_batch_size=max_batch_size)
    finite = [b for b in _bucket_bounds(registry, "batch_size") if b != float("inf")]
    assert min(finite) <= 1.0
    assert max(finite) >= max_batch_size


# Requirement 8.5: model_loaded goes 0 -> 1 once the model finishes loading
async def test_model_loaded_transitions_from_0_to_1(monkeypatch):
    release = threading.Event()

    class SlowLoadEngine(FakeClassifierEngine):
        def __init__(self, labels, model_name=None):
            release.wait(timeout=10)
            super().__init__(labels=labels)

    monkeypatch.setattr(main_module, "HFClassifierEngine", SlowLoadEngine)
    registry = CollectorRegistry()
    app = create_app(make_settings(), None, registry)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            try:
                assert registry.get_sample_value("model_loaded") == 0.0
                assert "model_loaded 0.0" in (await client.get("/metrics")).text
            finally:
                release.set()
            for _ in range(100):
                if registry.get_sample_value("model_loaded") == 1.0:
                    break
                await asyncio.sleep(0.05)
            assert registry.get_sample_value("model_loaded") == 1.0
            assert "model_loaded 1.0" in (await client.get("/metrics")).text
    assert registry.get_sample_value("model_loaded") == 0.0  # reset on shutdown


# Requirement 8.6: requests_rejected_total{reason="queue_full"} counts HTTP 429
async def test_requests_rejected_total_increments_for_429():
    engine = FakeClassifierEngine(delay_s=0.3)
    cfg = make_settings(MAX_BATCH_SIZE=1, MAX_QUEUE_SIZE=1, BATCH_WINDOW_MS=1)
    async with running_client(engine, cfg) as (client, _app, _e, registry):
        responses = await asyncio.gather(
            *(client.post("/classify", json={"comment": f"c{i}"}) for i in range(8))
        )
    n429 = sum(r.status_code == 429 for r in responses)
    assert n429 > 0
    assert _sample(registry, "requests_rejected_total", {"reason": "queue_full"}) == n429
    assert _sample(registry, "requests_rejected_total", {"reason": "timeout"}) == 0


# Requirement 8.6: requests_rejected_total{reason="timeout"} counts HTTP 504
async def test_requests_rejected_total_increments_for_504():
    engine = FakeClassifierEngine(delay_s=0.4)
    cfg = make_settings(REQUEST_TIMEOUT_S=0.05)
    async with running_client(engine, cfg) as (client, _app, _e, registry):
        response = await client.post("/classify", json={"comment": "slow"})
    assert response.status_code == 504
    assert _sample(registry, "requests_rejected_total", {"reason": "timeout"}) == 1
    assert _sample(registry, "requests_rejected_total", {"reason": "queue_full"}) == 0


# Requirement 8.7: inference_errors_total counts failed batches (not comments)
async def test_inference_errors_total_increments_for_failed_batches():
    engine = FakeClassifierEngine(fail_with=RuntimeError("boom"))
    async with running_client(engine) as (client, _app, _e, registry):
        assert _sample(registry, "inference_errors_total") == 0
        for _ in range(2):
            assert (await client.post("/classify", json={"comment": "x"})).status_code == 500
        failed_batches = len(engine.calls)
        assert _sample(registry, "inference_errors_total") == failed_batches >= 1
        engine.fail_with = None
        assert (await client.post("/classify", json={"comment": "x"})).status_code == 200
    assert _sample(registry, "inference_errors_total") == failed_batches
    assert _sample(registry, "comments_classified_total") == 1
