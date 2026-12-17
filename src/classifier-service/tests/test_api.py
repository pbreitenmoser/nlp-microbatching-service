"""API tests: /classify, validation, health/readiness, HTTP metrics.

Apps are built with ``create_app`` using an injected ``FakeClassifierEngine``
and a fresh ``CollectorRegistry`` per test/example, and are called in-process
through httpx's ASGI transport.
"""

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry

from app.config import Settings
from app.inference import FakeClassifierEngine
from app.main import create_app

MAX_COMMENT_LENGTH = 2000


def make_settings(**overrides) -> Settings:
    values = {"BATCH_WINDOW_MS": 5, "MAX_COMMENT_LENGTH": MAX_COMMENT_LENGTH}
    values.update(overrides)
    return Settings(**values)


@asynccontextmanager
async def running_client(engine=None, app_settings=None, registry=None):
    """Yield (client, app, engine, registry) with the app lifespan running.

    httpx's ASGITransport does not run lifespan events, so the app's lifespan
    context is entered explicitly.
    """
    engine = engine if engine is not None else FakeClassifierEngine()
    registry = registry if registry is not None else CollectorRegistry()
    app = create_app(app_settings or make_settings(), engine, registry)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, app, engine, registry


@pytest.fixture
def engine() -> FakeClassifierEngine:
    return FakeClassifierEngine()


@pytest.fixture
def registry() -> CollectorRegistry:
    return CollectorRegistry()


@pytest.fixture
async def client(engine, registry):
    async with running_client(engine, registry=registry) as (c, _app, _e, _r):
        yield c


# Non-blank comments within the configured length limit (default text()
# alphabet excludes surrogates, so the JSON body is always encodable).
valid_comments = st.text(max_size=MAX_COMMENT_LENGTH).filter(lambda s: s.strip() != "")
fake_labels = st.lists(
    st.text(min_size=1, max_size=30).filter(lambda s: s.strip() != ""),
    min_size=1,
    max_size=6,
    unique=True,
)


# Feature: nlp-microbatching-service, Property 1: Response echoes comment and
# reports the engine's top label/score
# **Validates: Requirements 1.2, 1.3, 1.4, 1.5**
@settings(max_examples=100, deadline=None)
@given(comment=valid_comments, labels=fake_labels)
def test_property_1_response_echoes_comment_and_top_result(comment, labels):
    async def scenario():
        engine = FakeClassifierEngine(labels=labels)
        async with running_client(engine) as (client, _app, _engine, _registry):
            response = await client.post("/classify", json={"comment": comment})
            return response, engine.result_for(comment)

    response, (expected_label, expected_score) = asyncio.run(scenario())

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"comment", "label", "score"}
    assert body["comment"] == comment
    assert body["label"] == expected_label
    assert body["label"] in labels
    assert body["score"] == pytest.approx(expected_score)
    assert 0.0 <= body["score"] <= 1.0


# Blank comments: empty or whitespace-only.
blank_comments = st.text(alphabet=" \t\n\r\x0b\x0c\u00a0\u2003\u3000", max_size=50)
# Over-length comments: strictly longer than MAX_COMMENT_LENGTH.
over_length_comments = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    min_size=MAX_COMMENT_LENGTH + 1,
    max_size=MAX_COMMENT_LENGTH + 100,
)


# Feature: nlp-microbatching-service, Property 2: Blank or over-length comments
# are rejected and never reach the engine
# **Validates: Requirements 2.2, 2.3, 2.4**
@settings(max_examples=100, deadline=None)
@given(comment=st.one_of(blank_comments, over_length_comments))
def test_property_2_blank_or_over_length_comments_are_rejected(comment):
    async def scenario():
        engine = FakeClassifierEngine()
        async with running_client(engine) as (client, _app, _engine, _registry):
            response = await client.post("/classify", json={"comment": comment})
        return response, engine

    response, engine = asyncio.run(scenario())

    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"detail"}
    assert isinstance(body["detail"], str) and body["detail"]
    assert engine.calls == []


# --------------------------------------------------------------------------
# Unit tests: error mapping, readiness, health, non-blocking behaviour
# --------------------------------------------------------------------------
import threading
import time

import app.main as main_module


def assert_error_body(response):
    body = response.json()
    assert set(body) == {"detail"}
    assert isinstance(body["detail"], str) and body["detail"]


# Requirement 2.1
@pytest.mark.parametrize(
    "kwargs",
    [
        {"json": {}},
        {"json": {"other": "x"}},
        {"content": b"{not json", "headers": {"content-type": "application/json"}},
        {"content": b"", "headers": {"content-type": "application/json"}},
        {"json": {"comment": 123}},
        {"json": {"comment": None}},
        {"json": {"comment": ["a"]}},
        {"json": ["comment"]},
    ],
    ids=["empty-object", "missing-field", "malformed-json", "empty-body",
         "int", "null", "list", "array-body"],
)
async def test_invalid_requests_return_422_and_skip_engine(client, engine, kwargs):
    response = await client.post("/classify", **kwargs)
    assert response.status_code == 422
    assert_error_body(response)
    assert engine.calls == []


# Requirement 5.2
async def test_queue_full_returns_429_with_retry_after():
    engine = FakeClassifierEngine(delay_s=0.3)
    cfg = make_settings(MAX_BATCH_SIZE=1, MAX_QUEUE_SIZE=1, BATCH_WINDOW_MS=1)
    async with running_client(engine, cfg) as (client, _app, _e, _r):
        responses = await asyncio.gather(
            *(client.post("/classify", json={"comment": f"c{i}"}) for i in range(8))
        )
    codes = [r.status_code for r in responses]
    assert set(codes) <= {200, 429}
    assert 200 in codes
    rejected = [r for r in responses if r.status_code == 429]
    assert rejected, codes
    for r in rejected:
        assert r.headers["retry-after"]
        assert_error_body(r)


# Requirement 5.3
async def test_timeout_returns_504():
    engine = FakeClassifierEngine(delay_s=0.4)
    cfg = make_settings(REQUEST_TIMEOUT_S=0.05)
    async with running_client(engine, cfg) as (client, _app, _e, _r):
        response = await client.post("/classify", json={"comment": "slow"})
    assert response.status_code == 504
    assert_error_body(response)


# Requirement 5.4
async def test_engine_failure_returns_500():
    engine = FakeClassifierEngine(fail_with=RuntimeError("boom"))
    async with running_client(engine) as (client, _app, _e, _r):
        response = await client.post("/classify", json={"comment": "x"})
        assert response.status_code == 500
        assert_error_body(response)
        # the service keeps working once the engine recovers
        engine.fail_with = None
        ok = await client.post("/classify", json={"comment": "x"})
    assert ok.status_code == 200


# Requirements 6.1-6.3: 503 before the model is loaded, 200 after
async def test_not_ready_until_model_loaded_then_ready(monkeypatch):
    release = threading.Event()

    class SlowLoadEngine(FakeClassifierEngine):
        def __init__(self, labels, model_name=None):
            release.wait(timeout=10)
            super().__init__(labels=labels)

    monkeypatch.setattr(main_module, "HFClassifierEngine", SlowLoadEngine)
    app = create_app(make_settings(), None, CollectorRegistry())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            try:
                assert (await client.get("/health")).status_code == 200
                ready = await client.get("/ready")
                assert ready.status_code == 503
                assert_error_body(ready)
                classify = await client.post("/classify", json={"comment": "hi"})
                assert classify.status_code == 503
                assert_error_body(classify)
            finally:
                release.set()

            for _ in range(100):
                if (await client.get("/ready")).status_code == 200:
                    break
                await asyncio.sleep(0.05)
            assert (await client.get("/ready")).status_code == 200
            assert (await client.post("/classify", json={"comment": "hi"})).status_code == 200
            assert (await client.get("/health")).status_code == 200


# Requirement 6.4
async def test_health_always_200(client):
    for _ in range(3):
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


# Requirement 14.3: the event loop keeps serving while a batch is in inference
async def test_requests_served_while_batch_under_inference():
    engine = FakeClassifierEngine(delay_s=0.5)
    cfg = make_settings(MAX_BATCH_SIZE=1, BATCH_WINDOW_MS=1)
    async with running_client(engine, cfg) as (client, _app, _e, _r):
        first = asyncio.create_task(client.post("/classify", json={"comment": "first"}))
        for _ in range(100):
            if engine.concurrent_calls:
                break
            await asyncio.sleep(0.01)
        assert engine.concurrent_calls == 1, "first batch never entered inference"

        start = time.perf_counter()
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/ready")).status_code == 200
        assert time.perf_counter() - start < 0.3  # not blocked by the 0.5 s inference

        second = await client.post("/classify", json={"comment": "second"})
        assert second.status_code == 200
        assert second.json()["comment"] == "second"
        assert (await first).status_code == 200


# --------------------------------------------------------------------------
# Property 19: HTTP status counters
# --------------------------------------------------------------------------
from collections import Counter as _Counter

# Each request is a kwargs dict for client.post("/classify", ...).
_invalid_request_kwargs = st.one_of(
    blank_comments.map(lambda c: {"json": {"comment": c}}),
    over_length_comments.map(lambda c: {"json": {"comment": c}}),
    st.sampled_from([
        {"json": {}},
        {"json": {"comment": 123}},
        {"json": {"comment": None}},
        {"json": ["comment"]},
        {"content": b"{not json", "headers": {"content-type": "application/json"}},
    ]),
)
_valid_request_kwargs = valid_comments.map(lambda c: {"json": {"comment": c}})


# Feature: nlp-microbatching-service, Property 19: HTTP status counters match
# observed responses
# **Validates: Requirements 8.2, 8.4**
@settings(max_examples=100, deadline=None)
@given(requests=st.lists(st.one_of(_valid_request_kwargs, _invalid_request_kwargs),
                         min_size=1, max_size=12))
def test_property_19_http_status_counters_match_observed_responses(requests):
    async def scenario():
        async with running_client() as (client, _app, _engine, registry):
            observed = _Counter()
            for kwargs in requests:
                response = await client.post("/classify", **kwargs)
                observed[str(response.status_code)] += 1
            # Non-/classify endpoints must not be counted.
            await client.get("/health")
            await client.get("/ready")
            return observed, registry

    observed, registry = asyncio.run(scenario())

    for status in ("200", "422"):
        recorded = registry.get_sample_value(
            "http_requests_total", {"endpoint": "/classify", "status": status}
        )
        assert (recorded or 0) == observed.get(status, 0), status
    assert set(observed) <= {"200", "422"}

    total = sum(
        s.value
        for m in registry.collect() if m.name == "http_requests"
        for s in m.samples if s.name == "http_requests_total"
    )
    assert total == len(requests)
