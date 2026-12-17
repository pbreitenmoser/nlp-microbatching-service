"""Microbatch scheduler.

Comments are queued in a bounded asyncio.Queue. A single background task takes
the first item, starts the batch window, collects up to ``max_batch_size``
items (or until the window elapses), and runs the blocking engine call in an
executor. Each submitter awaits its own future.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass

from .inference import ClassifierEngine
from .metrics import Metrics

logger = logging.getLogger(__name__)


class QueueFullError(Exception):
    """Raised by submit() when the queue is at Max_Queue_Size."""


class SchedulerStoppedError(Exception):
    """Set on futures that were still queued when the scheduler stopped."""


@dataclass
class PendingItem:
    comment: str
    future: asyncio.Future[tuple[str, float]]
    enqueued_at: float


class MicrobatchScheduler:
    def __init__(
        self,
        engine: ClassifierEngine,
        max_batch_size: int,
        batch_window_s: float,
        max_queue_size: int,
        executor: Executor | None,
        metrics: Metrics,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if batch_window_s <= 0:
            raise ValueError(f"batch_window_s must be > 0, got {batch_window_s}")
        if max_queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size}")
        self._engine = engine
        self._max_batch_size = max_batch_size
        self._batch_window_s = batch_window_s
        self._max_queue_size = max_queue_size
        self._owns_executor = executor is None
        # A single worker guarantees at most one batch under inference (Req 4.3).
        self._executor: Executor = executor or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="inference"
        )
        self._metrics = metrics
        self._queue: asyncio.Queue[PendingItem] = asyncio.Queue(maxsize=max_queue_size)
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    # ------------------------------------------------------------------ API

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.get_running_loop().create_task(self._run(), name="microbatch-scheduler")

    async def stop(self) -> None:
        """Graceful stop: finish the batch in flight, then fail leftover queued items."""
        if self._task is None:
            return
        assert self._stop_event is not None
        self._stop_event.set()
        try:
            await self._task
        finally:
            self._task = None
            self._drain_queue_with_error()
            if self._owns_executor and isinstance(self._executor, ThreadPoolExecutor):
                self._executor.shutdown(wait=True)

    async def submit(self, comment: str) -> tuple[str, float]:
        """Queue a comment and wait for its result.

        Raises QueueFullError if the queue is full. If the awaiting caller is
        cancelled (timeout, disconnect), the future is cancelled and the
        scheduler skips the item.
        """
        loop = asyncio.get_running_loop()
        item = PendingItem(comment=comment, future=loop.create_future(), enqueued_at=loop.time())
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            raise QueueFullError(
                f"queue is full (max_queue_size={self._max_queue_size})"
            ) from None
        self._update_queue_gauge()
        return await item.future

    # ----------------------------------------------------------- internals

    def _update_queue_gauge(self) -> None:
        self._metrics.microbatch_queue_size.set(self._queue.qsize())

    def _drain_queue_with_error(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if not item.future.done():
                item.future.set_exception(SchedulerStoppedError("service is shutting down"))
        self._update_queue_gauge()

    async def _get_first(self) -> PendingItem | None:
        """Wait for the next item, or return None if stop was requested."""
        assert self._stop_event is not None
        if self._stop_event.is_set():
            return None
        getter = asyncio.ensure_future(self._queue.get())
        stopper = asyncio.ensure_future(self._stop_event.wait())
        try:
            await asyncio.wait({getter, stopper}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            getter.cancel()
            stopper.cancel()
            raise
        stopper.cancel()
        if getter.done() and not getter.cancelled():
            return getter.result()
        getter.cancel()
        # The getter may have completed in the same tick; do not lose the item.
        await asyncio.gather(getter, return_exceptions=True)
        if not getter.cancelled() and getter.exception() is None:
            return getter.result()
        return None

    async def _collect_batch(self, first: PendingItem) -> tuple[list[PendingItem], str]:
        """Collect items after ``first``. The window starts now (Req 3.4)."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._batch_window_s
        batch = [first]
        while len(batch) < self._max_batch_size:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
            if item.future.done():  # cancelled by timeout/disconnect (Req 5.5)
                continue
            batch.append(item)
        reason = "size" if len(batch) >= self._max_batch_size else "timeout"
        return batch, reason

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self._get_first()
            if first is None:
                return
            self._update_queue_gauge()
            if first.future.done():
                continue
            batch, reason = await self._collect_batch(first)
            self._update_queue_gauge()
            batch = [i for i in batch if not i.future.done()]
            if not batch:
                continue
            try:
                await self._dispatch(loop, batch, reason)
            except Exception:  # never let the loop die
                logger.exception("unexpected scheduler error")
            if self._stop_event is not None and self._stop_event.is_set():
                return

    async def _dispatch(
        self, loop: asyncio.AbstractEventLoop, batch: list[PendingItem], reason: str
    ) -> None:
        m = self._metrics
        started = loop.time()
        for item in batch:
            m.batch_wait_time_seconds.observe(max(0.0, started - item.enqueued_at))

        comments = [i.comment for i in batch]
        t0 = time.perf_counter()
        error: BaseException | None = None
        results: list[tuple[str, float]] = []
        try:
            results = await loop.run_in_executor(
                self._executor, self._engine.classify_batch, comments
            )
            if len(results) != len(batch):
                raise RuntimeError(
                    f"engine returned {len(results)} results for {len(batch)} comments"
                )
        except Exception as exc:
            error = exc
        m.batch_inference_duration_seconds.observe(time.perf_counter() - t0)
        m.batches_processed_total.inc()
        m.batch_trigger_total.labels(reason=reason).inc()
        m.batch_size.observe(len(batch))

        if error is not None:
            logger.error("inference failed for batch of %d: %r", len(batch), error)
            m.inference_errors_total.inc()
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(error)
            return

        for item, (label, score) in zip(batch, results):
            m.comments_classified_total.inc()
            m.comments_classified_by_label_total.labels(label=label).inc()
            m.classification_score.observe(score)
            if not item.future.done():
                item.future.set_result((label, score))
