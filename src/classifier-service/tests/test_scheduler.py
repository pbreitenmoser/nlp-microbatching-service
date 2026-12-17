"""Tests for app.scheduler.MicrobatchScheduler.

Shared helpers (FakeClassifierEngine, per-test CollectorRegistry) live at the top;
later property/unit tests append below.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry

from app.inference import FakeClassifierEngine
from app.metrics import Metrics
from app.scheduler import MicrobatchScheduler

# --------------------------------------------------------------- helpers

comment_text = st.text(min_size=1, max_size=40).filter(lambda s: s.strip())


def sample_value(registry: CollectorRegistry, name: str, labels: dict | None = None) -> float:
    value = registry.get_sample_value(name, labels or {})
    return 0.0 if value is None else value


def make_scheduler(
    engine: FakeClassifierEngine,
    *,
    max_batch_size: int,
    batch_window_s: float,
    max_queue_size: int = 1000,
) -> tuple[MicrobatchScheduler, CollectorRegistry]:
    registry = CollectorRegistry()  # fresh registry per scheduler/test
    metrics = Metrics(registry, max_batch_size=max_batch_size)
    metrics.init_series(engine.labels)
    scheduler = MicrobatchScheduler(
        engine=engine,
        max_batch_size=max_batch_size,
        batch_window_s=batch_window_s,
        max_queue_size=max_queue_size,
        executor=None,
        metrics=metrics,
    )
    return scheduler, registry


@asynccontextmanager
async def running(scheduler: MicrobatchScheduler):
    await scheduler.start()
    try:
        yield scheduler
    finally:
        await scheduler.stop()


# ------------------------------------------------- Property 4 (task 4.2)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    comments=st.lists(comment_text, min_size=1, max_size=16),
)
def test_size_trigger_dispatches_without_waiting_for_window(comments: list[str]) -> None:
    """Feature: nlp-microbatching-service, Property 4: Size trigger dispatches without waiting for the window

    **Validates: Requirements 3.2**
    """
    window_s = 30.0  # far longer than the test can run
    n = len(comments)

    async def scenario() -> tuple[list, float, FakeClassifierEngine, CollectorRegistry]:
        engine = FakeClassifierEngine()
        scheduler, registry = make_scheduler(
            engine, max_batch_size=n, batch_window_s=window_s
        )
        async with running(scheduler):
            t0 = time.perf_counter()
            results = await asyncio.wait_for(
                asyncio.gather(*(scheduler.submit(c) for c in comments)),
                timeout=window_s / 3,
            )
            elapsed = time.perf_counter() - t0
        return results, elapsed, engine, registry

    results, elapsed, engine, registry = asyncio.run(scenario())

    # All N futures resolved well before the window elapsed.
    assert elapsed < window_s / 3
    # Exactly one batch containing all N comments, in submission order.
    assert engine.calls == [comments]
    assert results == [engine.result_for(c) for c in comments]
    # Dispatch recorded as a size trigger, not a timeout.
    assert sample_value(registry, "batch_trigger_total", {"reason": "size"}) == 1
    assert sample_value(registry, "batch_trigger_total", {"reason": "timeout"}) == 0


# ------------------------------------------------- Property 5 (task 4.3)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    data=st.data(),
    max_batch_size=st.integers(min_value=2, max_value=12),
    window_s=st.floats(min_value=0.02, max_value=0.05),
)
def test_window_trigger_dispatches_partial_batch(
    data: st.DataObject, max_batch_size: int, window_s: float
) -> None:
    """Feature: nlp-microbatching-service, Property 5: Window trigger dispatches a partial batch

    **Validates: Requirements 3.3**
    """
    k = data.draw(st.integers(min_value=1, max_value=max_batch_size - 1), label="k")
    comments = data.draw(st.lists(comment_text, min_size=k, max_size=k), label="comments")

    async def scenario() -> tuple[list, float, FakeClassifierEngine, CollectorRegistry]:
        engine = FakeClassifierEngine()
        scheduler, registry = make_scheduler(
            engine, max_batch_size=max_batch_size, batch_window_s=window_s
        )
        async with running(scheduler):
            t0 = time.perf_counter()
            results = await asyncio.wait_for(
                asyncio.gather(*(scheduler.submit(c) for c in comments)),
                timeout=window_s + 5.0,
            )
            elapsed = time.perf_counter() - t0
        return results, elapsed, engine, registry

    results, elapsed, engine, registry = asyncio.run(scenario())

    # Dispatch only happened once the window elapsed (small tolerance for timer granularity).
    assert elapsed >= window_s - 0.01
    # Exactly one batch, of size k, with the submitted comments in order.
    assert engine.calls == [comments]
    assert len(engine.calls[0]) == k < max_batch_size
    assert results == [engine.result_for(c) for c in comments]
    # Recorded as a timeout trigger, not a size trigger.
    assert sample_value(registry, "batch_trigger_total", {"reason": "timeout"}) == 1
    assert sample_value(registry, "batch_trigger_total", {"reason": "size"}) == 0


# ------------------------------------------------- Property 6 (task 4.4)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    comments=st.lists(comment_text, min_size=1, max_size=40),
    max_batch_size=st.integers(min_value=1, max_value=8),
    window_s=st.floats(min_value=0.005, max_value=0.02),
    gaps=st.lists(st.sampled_from([0.0, 0.0, 0.0, 0.002, 0.01]), min_size=40, max_size=40),
)
def test_batch_size_never_exceeds_maximum(
    comments: list[str], max_batch_size: int, window_s: float, gaps: list[float]
) -> None:
    """Feature: nlp-microbatching-service, Property 6: Batch size never exceeds the configured maximum

    **Validates: Requirements 3.5**
    """

    async def scenario() -> tuple[list, FakeClassifierEngine]:
        engine = FakeClassifierEngine()
        scheduler, _ = make_scheduler(
            engine, max_batch_size=max_batch_size, batch_window_s=window_s
        )
        async with running(scheduler):
            tasks = []
            for comment, gap in zip(comments, gaps):
                tasks.append(asyncio.ensure_future(scheduler.submit(comment)))
                await asyncio.sleep(gap)  # gap 0 still yields to the event loop
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=10.0)
        return results, engine

    results, engine = asyncio.run(scenario())

    # Every batch respects the limit and is non-empty.
    assert all(1 <= len(batch) <= max_batch_size for batch in engine.calls)
    # Batches partition exactly the submitted comments (nothing lost or duplicated).
    flattened = [c for batch in engine.calls for c in batch]
    assert sorted(flattened) == sorted(comments)
    assert len(results) == len(comments)


# ------------------------------------------------- Property 7 (task 4.5)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    comments=st.lists(comment_text, min_size=1, max_size=40, unique=True),
    max_batch_size=st.integers(min_value=1, max_value=8),
    window_s=st.floats(min_value=0.005, max_value=0.02),
    gaps=st.lists(st.sampled_from([0.0, 0.0, 0.0, 0.002, 0.01]), min_size=40, max_size=40),
)
def test_fifo_ordering_across_batches(
    comments: list[str], max_batch_size: int, window_s: float, gaps: list[float]
) -> None:
    """Feature: nlp-microbatching-service, Property 7: FIFO ordering

    **Validates: Requirements 3.6**
    """

    async def scenario() -> FakeClassifierEngine:
        engine = FakeClassifierEngine()
        scheduler, _ = make_scheduler(
            engine, max_batch_size=max_batch_size, batch_window_s=window_s
        )
        async with running(scheduler):
            tasks = []
            for comment, gap in zip(comments, gaps):
                # Each task starts (and enqueues) before the next one is created.
                task = asyncio.ensure_future(scheduler.submit(comment))
                tasks.append(task)
                await asyncio.sleep(gap)  # gap 0 still yields, so the task runs first
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=10.0)
        return engine

    engine = asyncio.run(scenario())

    # Batches concatenated in dispatch order equal the submission order.
    assert [c for batch in engine.calls for c in batch] == comments


# ------------------------------------------------- Property 8 (task 4.6)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    # Duplicates allowed on purpose: identical text must still map back per caller.
    comments=st.lists(comment_text, min_size=1, max_size=40),
    max_batch_size=st.integers(min_value=1, max_value=8),
    window_s=st.floats(min_value=0.005, max_value=0.02),
)
def test_each_request_receives_its_own_result(
    comments: list[str], max_batch_size: int, window_s: float
) -> None:
    """Feature: nlp-microbatching-service, Property 8: Each request receives its own result

    **Validates: Requirements 3.1, 3.7**
    """

    async def scenario() -> tuple[list, FakeClassifierEngine]:
        engine = FakeClassifierEngine()
        scheduler, _ = make_scheduler(
            engine, max_batch_size=max_batch_size, batch_window_s=window_s
        )
        async with running(scheduler):
            results = await asyncio.wait_for(
                asyncio.gather(*(scheduler.submit(c) for c in comments)),
                timeout=10.0,
            )
        return results, engine

    results, engine = asyncio.run(scenario())

    # Caller i gets exactly what the engine computes for its own comment i,
    # independent of how the comments were grouped into batches.
    assert results == [engine.result_for(c) for c in comments]


# ------------------------------------------------- Property 9 (task 4.7)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    comments=st.lists(comment_text, min_size=1, max_size=30),
    max_batch_size=st.integers(min_value=1, max_value=8),
    window_s=st.floats(min_value=0.005, max_value=0.02),
    gaps=st.lists(st.sampled_from([0.0, 0.0, 0.002, 0.01]), min_size=30, max_size=30),
)
def test_batch_invariance(
    comments: list[str], max_batch_size: int, window_s: float, gaps: list[float]
) -> None:
    """Feature: nlp-microbatching-service, Property 9: Batch-invariance

    **Validates: Requirements 3.10**
    """

    async def scenario() -> list[tuple[str, float]]:
        engine = FakeClassifierEngine()
        scheduler, _ = make_scheduler(
            engine, max_batch_size=max_batch_size, batch_window_s=window_s
        )
        async with running(scheduler):
            tasks = []
            for comment, gap in zip(comments, gaps):
                tasks.append(asyncio.ensure_future(scheduler.submit(comment)))
                await asyncio.sleep(gap)  # varies how comments are partitioned into batches
            return await asyncio.wait_for(asyncio.gather(*tasks), timeout=10.0)

    batched = asyncio.run(scenario())

    # Reference: each comment classified alone, bypassing the scheduler.
    solo_engine = FakeClassifierEngine()
    alone = [solo_engine.classify_batch([c])[0] for c in comments]

    assert batched == alone


# ------------------------------------------------- Property 11 (task 4.8)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    comments=st.lists(comment_text, min_size=2, max_size=30),
    max_batch_size=st.integers(min_value=1, max_value=4),
    window_s=st.floats(min_value=0.001, max_value=0.01),
    delay_s=st.floats(min_value=0.002, max_value=0.01),
    gaps=st.lists(st.sampled_from([0.0, 0.0, 0.001, 0.003]), min_size=30, max_size=30),
)
def test_at_most_one_batch_in_flight(
    comments: list[str],
    max_batch_size: int,
    window_s: float,
    delay_s: float,
    gaps: list[float],
) -> None:
    """Feature: nlp-microbatching-service, Property 11: At most one batch in flight

    **Validates: Requirements 4.3**
    """

    async def scenario() -> tuple[list, FakeClassifierEngine]:
        # Slow engine so later batches become ready while an earlier one is still running.
        engine = FakeClassifierEngine(delay_s=delay_s)
        scheduler, _ = make_scheduler(
            engine, max_batch_size=max_batch_size, batch_window_s=window_s
        )
        async with running(scheduler):
            tasks = []
            for comment, gap in zip(comments, gaps):
                tasks.append(asyncio.ensure_future(scheduler.submit(comment)))
                await asyncio.sleep(gap)
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=30.0)
        return results, engine

    results, engine = asyncio.run(scenario())

    assert len(results) == len(comments)
    assert engine.calls  # engine was actually exercised
    assert engine.max_concurrent_calls <= 1
    assert engine.concurrent_calls == 0


# ------------------------------------------------- Property 12 (task 4.9)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    batch_size=st.integers(min_value=1, max_value=6),
    before=st.lists(comment_text, min_size=0, max_size=12),
    failing_seed=st.lists(comment_text, min_size=6, max_size=6),
    after=st.lists(comment_text, min_size=1, max_size=12),
)
def test_engine_failure_fails_only_affected_batch(
    batch_size: int, before: list[str], failing_seed: list[str], after: list[str]
) -> None:
    """Feature: nlp-microbatching-service, Property 12: Engine failure fails only the affected batch

    **Validates: Requirements 5.4**
    """
    failing = failing_seed[:batch_size]
    failure = RuntimeError("boom: injected inference failure")

    async def scenario():
        engine = FakeClassifierEngine()
        # Waves are awaited one at a time; the window flushes any partial batch.
        scheduler, registry = make_scheduler(
            engine, max_batch_size=batch_size, batch_window_s=0.01
        )
        async with running(scheduler):
            before_results = await asyncio.wait_for(
                asyncio.gather(*(scheduler.submit(c) for c in before)), timeout=10.0
            )
            calls_before = len(engine.calls)

            # Exactly one full batch (size trigger) hits the injected failure.
            engine.fail_next(1, failure)
            failed_results = await asyncio.wait_for(
                asyncio.gather(
                    *(scheduler.submit(c) for c in failing), return_exceptions=True
                ),
                timeout=10.0,
            )
            errors_after_failure = sample_value(registry, "inference_errors_total")
            alive_after_failure = scheduler._task is not None and not scheduler._task.done()

            after_results = await asyncio.wait_for(
                asyncio.gather(*(scheduler.submit(c) for c in after)), timeout=10.0
            )
            alive_at_end = scheduler._task is not None and not scheduler._task.done()
            errors_at_end = sample_value(registry, "inference_errors_total")
        return (
            engine,
            before_results,
            calls_before,
            failed_results,
            errors_after_failure,
            alive_after_failure,
            after_results,
            alive_at_end,
            errors_at_end,
        )

    (
        engine,
        before_results,
        calls_before,
        failed_results,
        errors_after_failure,
        alive_after_failure,
        after_results,
        alive_at_end,
        errors_at_end,
    ) = asyncio.run(scenario())

    # Batches before the failure succeeded with their own results.
    assert before_results == [engine.result_for(c) for c in before]
    # Every request in the failed batch received the engine's exception, and only that batch failed.
    assert engine.calls[calls_before] == failing
    assert len(failed_results) == batch_size
    assert all(r is failure for r in failed_results)
    # inference_errors_total increased by exactly 1 for the failed batch.
    assert errors_after_failure == 1
    # The scheduler survived and later batches succeeded.
    assert alive_after_failure
    assert after_results == [engine.result_for(c) for c in after]
    assert alive_at_end
    assert errors_at_end == 1


# ------------------------------------------------- Property 13 (task 4.10)


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    comments=st.lists(comment_text, min_size=1, max_size=20, unique=True),
    cancel_mask=st.lists(st.booleans(), min_size=20, max_size=20),
    max_batch_size=st.integers(min_value=1, max_value=6),
)
def test_cancelled_requests_are_skipped(
    comments: list[str], cancel_mask: list[bool], max_batch_size: int
) -> None:
    """Feature: nlp-microbatching-service, Property 13: Cancelled requests are skipped

    **Validates: Requirements 5.5**
    """
    blocker = "b" * 50  # longer than any generated comment, so it is always distinct
    cancelled = [c for c, flag in zip(comments, cancel_mask) if flag]
    kept = [c for c, flag in zip(comments, cancel_mask) if not flag]

    async def scenario():
        # Slow engine: the blocker batch is in flight while the others sit in the queue.
        engine = FakeClassifierEngine(delay_s=0.05)
        scheduler, _ = make_scheduler(
            engine, max_batch_size=max_batch_size, batch_window_s=0.005
        )
        async with running(scheduler):
            blocker_task = asyncio.ensure_future(scheduler.submit(blocker))
            while engine.concurrent_calls == 0:  # wait until the blocker is in the engine
                await asyncio.sleep(0.001)

            tasks = {c: asyncio.ensure_future(scheduler.submit(c)) for c in comments}
            await asyncio.sleep(0)  # let every submit() enqueue its item
            for c in cancelled:
                tasks[c].cancel()

            blocker_result = await asyncio.wait_for(blocker_task, timeout=10.0)
            kept_results = await asyncio.wait_for(
                asyncio.gather(*(tasks[c] for c in kept)), timeout=10.0
            )
            cancelled_outcomes = await asyncio.gather(
                *(tasks[c] for c in cancelled), return_exceptions=True
            )
        return engine, blocker_result, kept_results, cancelled_outcomes

    engine, blocker_result, kept_results, cancelled_outcomes = asyncio.run(scenario())

    dispatched = [c for batch in engine.calls for c in batch]
    # Cancelled comments never reach the engine.
    assert not set(cancelled) & set(dispatched)
    assert all(isinstance(o, asyncio.CancelledError) for o in cancelled_outcomes)
    # The remaining comments are dispatched exactly once, in order, with their own results.
    assert dispatched == [blocker] + kept
    assert blocker_result == engine.result_for(blocker)
    assert kept_results == [engine.result_for(c) for c in kept]
    assert all(1 <= len(batch) <= max_batch_size for batch in engine.calls)


# ------------------------------------------------- Unit tests (task 4.11)


class RecordingEngine(FakeClassifierEngine):
    """Fake engine that records the executing thread and call start/end events."""

    def __init__(self, *, first_call_delay_s: float = 0.0) -> None:
        super().__init__()
        self.first_call_delay_s = first_call_delay_s
        self.thread_ids: list[int] = []
        self.started = 0
        self.finished = 0

    def classify_batch(self, comments: list[str]) -> list[tuple[str, float]]:
        import threading

        self.thread_ids.append(threading.get_ident())
        first = self.started == 0
        self.started += 1
        try:
            if first and self.first_call_delay_s:
                time.sleep(self.first_call_delay_s)
            return super().classify_batch(comments)
        finally:
            self.finished += 1


async def _until(predicate, timeout: float = 5.0) -> None:
    deadline = time.perf_counter() + timeout
    while not predicate():
        assert time.perf_counter() < deadline, "condition not reached in time"
        await asyncio.sleep(0.005)


def test_window_starts_when_first_item_is_taken_not_when_enqueued() -> None:
    """Req 3.4: an item that waited in the queue behind a running batch still
    gets a full window once taken, so a later arrival joins its batch.

    No injectable clock exists, so timings use wide margins (0.3 s+).
    """
    window_s = 0.4

    async def scenario() -> RecordingEngine:
        engine = RecordingEngine(first_call_delay_s=0.6)
        scheduler, _ = make_scheduler(engine, max_batch_size=4, batch_window_s=window_s)
        async with running(scheduler):
            a = asyncio.ensure_future(scheduler.submit("a"))
            await _until(lambda: engine.started == 1)  # batch 1 is under inference
            await asyncio.sleep(0.1)
            x = asyncio.ensure_future(scheduler.submit("x"))  # waits ~0.5 s > window
            await _until(lambda: engine.finished == 1)  # x is taken right about now
            await asyncio.sleep(0.1)
            y = asyncio.ensure_future(scheduler.submit("y"))  # inside x's fresh window
            await asyncio.gather(a, x, y)
        return engine

    engine = asyncio.run(scenario())
    assert engine.calls == [["a"], ["x", "y"]]


def test_queue_full_raises_queue_full_error() -> None:
    """Req 4.1: submit() fails fast when the queue holds max_queue_size items."""
    from app.scheduler import QueueFullError

    async def scenario() -> tuple[bool, float]:
        engine = FakeClassifierEngine()
        # Scheduler is intentionally not started, so nothing drains the queue.
        scheduler, registry = make_scheduler(
            engine, max_batch_size=4, batch_window_s=1.0, max_queue_size=2
        )
        pending = [asyncio.ensure_future(scheduler.submit(c)) for c in ("a", "b")]
        await asyncio.sleep(0)
        raised = False
        try:
            await scheduler.submit("c")
        except QueueFullError:
            raised = True
        for p in pending:
            p.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        return raised, sample_value(registry, "microbatch_queue_size")

    raised, gauge = asyncio.run(scenario())
    assert raised
    assert gauge == 2


def test_graceful_shutdown_completes_in_flight_batch() -> None:
    """Req 5.6: stop() lets the batch under inference finish and resolve its
    futures; items still queued fail with SchedulerStoppedError."""
    from app.scheduler import SchedulerStoppedError

    async def scenario():
        engine = RecordingEngine(first_call_delay_s=0.3)
        scheduler, _ = make_scheduler(engine, max_batch_size=1, batch_window_s=1.0)
        await scheduler.start()
        in_flight = asyncio.ensure_future(scheduler.submit("in-flight"))
        await _until(lambda: engine.started == 1)
        queued = asyncio.ensure_future(scheduler.submit("queued"))
        await asyncio.sleep(0.01)
        await scheduler.stop()  # returns only after the in-flight batch is done
        return engine, in_flight, queued

    engine, in_flight, queued = asyncio.run(scenario())
    assert engine.finished == 1
    assert in_flight.result() == engine.result_for("in-flight")
    assert isinstance(queued.exception(), SchedulerStoppedError)
    assert engine.calls == [["in-flight"]]


def test_engine_runs_off_the_event_loop_thread() -> None:
    """Req 5.2: classify_batch executes in a worker thread, and the event loop
    stays responsive while it blocks."""
    import threading

    async def scenario():
        engine = RecordingEngine(first_call_delay_s=0.3)
        scheduler, _ = make_scheduler(engine, max_batch_size=1, batch_window_s=1.0)
        loop_thread = threading.get_ident()
        ticks = 0
        async with running(scheduler):
            task = asyncio.ensure_future(scheduler.submit("a"))
            await _until(lambda: engine.started == 1)
            while not task.done():  # loop keeps ticking during inference
                await asyncio.sleep(0.01)
                ticks += 1
            await task
        return engine, loop_thread, ticks

    engine, loop_thread, ticks = asyncio.run(scenario())
    assert engine.thread_ids and all(t != loop_thread for t in engine.thread_ids)
    assert ticks >= 5
