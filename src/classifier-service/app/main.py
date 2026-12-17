"""FastAPI application: routes, lifespan, HTTP metrics.

Use ``create_app()`` to build an app (tests inject an engine and a registry).
``app`` at the bottom of the module is the instance served by uvicorn.
"""
import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .inference import ClassifierEngine, HFClassifierEngine
from .metrics import Metrics
from .models import ClassifyResponse, ErrorResponse, make_classify_request_model
from .scheduler import MicrobatchScheduler, QueueFullError, SchedulerStoppedError

logger = logging.getLogger(__name__)

CLASSIFY_PATH = "/classify"
RETRY_AFTER_SECONDS = "1"


def _error(status: int, detail: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=ErrorResponse(detail=detail).model_dump(),
        headers=headers,
    )


def create_app(
    settings: Settings | None = None,
    engine: ClassifierEngine | None = None,
    registry: CollectorRegistry | None = None,
) -> FastAPI:
    """Build the application.

    ``settings`` defaults to ``Settings()`` read from the environment; invalid
    configuration raises here, so the process fails before serving anything.
    If ``engine`` is given it is used directly (no model download, ready at
    startup); otherwise the Hugging Face engine is loaded in a background
    thread so /health answers while the model loads.
    """
    settings = settings or Settings()
    registry = registry or CollectorRegistry()
    metrics = Metrics(registry, max_batch_size=settings.MAX_BATCH_SIZE)
    metrics.init_series(settings.LABEL_SET)
    RequestModel = make_classify_request_model(settings.MAX_COMMENT_LENGTH)

    state: dict = {"scheduler": None, "shutting_down": False, "load_task": None}

    def _load_engine() -> ClassifierEngine:
        os.environ.setdefault("HF_HOME", settings.HF_HOME)
        return HFClassifierEngine(settings.LABEL_SET, settings.MODEL_NAME)

    async def _start_engine(loaded: ClassifierEngine | None) -> None:
        try:
            if loaded is None:
                loaded = await asyncio.to_thread(_load_engine)
            if state["shutting_down"]:
                return
            scheduler = MicrobatchScheduler(
                engine=loaded,
                max_batch_size=settings.MAX_BATCH_SIZE,
                batch_window_s=settings.BATCH_WINDOW_MS / 1000.0,
                max_queue_size=settings.MAX_QUEUE_SIZE,
                executor=None,
                metrics=metrics,
            )
            await scheduler.start()
            state["scheduler"] = scheduler
            metrics.model_loaded.set(1)
            logger.info("model loaded; scheduler started")
        except Exception:
            logger.exception("model loading failed; service stays not ready")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        metrics.model_loaded.set(0)
        if engine is not None:
            await _start_engine(engine)
        else:
            state["load_task"] = asyncio.create_task(_start_engine(None))
        try:
            yield
        finally:
            state["shutting_down"] = True
            metrics.model_loaded.set(0)
            task = state["load_task"]
            if task is not None:
                await task
            scheduler = state["scheduler"]
            if scheduler is not None:
                await scheduler.stop()  # finishes the in-flight batch (Req 5.6)

    app = FastAPI(title="Classifier Service", lifespan=lifespan)
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.registry = registry

    # ----------------------------------------------------------- handlers
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, exc: RequestValidationError):
        parts = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
            parts.append(f"{loc}: {err.get('msg')}" if loc else str(err.get("msg")))
        return _error(422, "; ".join(parts) or "invalid request")

    @app.exception_handler(StarletteHTTPException)
    async def _http_handler(_: Request, exc: StarletteHTTPException):
        return _error(exc.status_code, str(exc.detail), getattr(exc, "headers", None))

    # --------------------------------------------------------- middleware
    @app.middleware("http")
    async def _http_metrics(request: Request, call_next):
        if request.url.path != CLASSIFY_PATH:
            return await call_next(request)
        metrics.http_requests_in_flight.inc()
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.http_requests_in_flight.dec()
            metrics.http_request_duration_seconds.labels(endpoint=CLASSIFY_PATH).observe(
                time.perf_counter() - start
            )
            metrics.http_requests_total.labels(
                endpoint=CLASSIFY_PATH, status=str(status)
            ).inc()

    # ------------------------------------------------------------- routes
    @app.post(
        CLASSIFY_PATH,
        response_model=ClassifyResponse,
        responses={
            s: {"model": ErrorResponse} for s in (422, 429, 500, 503, 504)
        },
    )
    async def classify(body: RequestModel):  # validated before the scheduler is touched
        scheduler: MicrobatchScheduler | None = state["scheduler"]
        if scheduler is None or state["shutting_down"]:
            return _error(503, "service is not ready or is shutting down")
        try:
            label, score = await asyncio.wait_for(
                scheduler.submit(body.comment), timeout=settings.REQUEST_TIMEOUT_S
            )
        except QueueFullError:
            metrics.requests_rejected_total.labels(reason="queue_full").inc()
            return _error(
                429, "queue is full, retry later", {"Retry-After": RETRY_AFTER_SECONDS}
            )
        except asyncio.TimeoutError:
            # wait_for cancelled the pending future; the scheduler skips it.
            metrics.requests_rejected_total.labels(reason="timeout").inc()
            return _error(504, "classification timed out")
        except SchedulerStoppedError:
            return _error(503, "service is shutting down")
        except Exception as exc:
            logger.error("classification failed: %r", exc)
            return _error(500, f"inference failed: {exc}")
        return ClassifyResponse(comment=body.comment, label=label, score=score)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        if state["scheduler"] is None or state["shutting_down"]:
            return _error(503, "model not loaded")
        return {"status": "ready"}

    @app.get("/metrics")
    async def metrics_endpoint():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


# Served by uvicorn: ``uvicorn app.main:app``.
app = create_app()
