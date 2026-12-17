# NLP Microbatching Service

An NLP inference service for the fictional online newspaper "30Sekunden" (publisher: Truemedia). It classifies reader comments (German or English) into one of several comment labels with the Hugging Face zero-shot-classification pipeline `facebook/bart-large-mnli`. Concurrent requests are grouped into microbatches before they reach the model. Prometheus scrapes the service metrics and a pre-provisioned Grafana dashboard visualizes them.

Everything needed to run the project is under `src/`:

```
src/
  classifier-service/   FastAPI app (app/), tests, Dockerfile
  prometheus/           prometheus.yml
  grafana/              provisioning/ (data source, dashboard loader) and dashboards/classifier-dashboard.json
  loadtest/             script.js (k6)
  docker-compose.yml
  .env.example
```

## Contents

1. [Prerequisites](#prerequisites)
2. [Start and stop](#start-and-stop)
3. [URLs](#urls)
4. [Trying the service](#trying-the-service)
5. [Configuration](#configuration)
6. [How microbatching works](#how-microbatching-works)
7. [Design decisions](#design-decisions)
8. [Metrics](#metrics)
9. [Grafana dashboard](#grafana-dashboard)
10. [Load test](#load-test)
11. [Running the tests](#running-the-tests)

## Prerequisites

- Docker with the Compose plugin (`docker compose`), or Podman with `podman compose` (which needs a compose provider such as `docker-compose` or `podman-compose` installed).
- About 3 GB of free disk space (the model alone is about 1.6 GB, plus images).
- Internet access on the first start (model and image download).
- Free host ports 8080, 9090 and 3000.
- Optional, to run the automated tests outside a container: Python 3.11 or newer.

The stack uses no Docker socket mounts, no host networking, no BuildKit-only syntax and no SELinux volume flags, so it runs the same way on Docker and Podman. The classifier container runs as a non-root user.

## Start and stop

All commands run in `src/`. Configuration is optional: every value has a default. To change values, copy `.env.example` to `.env` first.

```bash
cd src
cp .env.example .env     # optional
```

| Action | Docker | Podman |
|---|---|---|
| Start (build and run) | `docker compose up --build` | `podman compose up --build` |
| Start in background | `docker compose up --build -d` | `podman compose up --build -d` |
| Stop (keep model cache) | `docker compose down` | `podman compose down` |
| Stop and delete model cache | `docker compose down -v` | `podman compose down -v` |
| Start with load test | `docker compose --profile loadtest up --build` | `podman compose --profile loadtest up --build` |

With `alias docker=podman` the Docker commands work unchanged on Podman.

### First start: model download (about 1.6 GB)

On the first start the classifier downloads `facebook/bart-large-mnli` (about 1.6 GB) from the Hugging Face hub into the named volume `model-cache`. Expect roughly 2 to 10 minutes depending on bandwidth, plus loading the model into memory (typically under a minute). During this time:

- `GET /health` returns 200 immediately.
- `GET /ready` and `POST /classify` return 503, and the gauge `model_loaded` is 0.
- Prometheus and Grafana are already available (they do not wait for the classifier), so the dashboard can be opened while the download runs.
- The container health check uses `/ready` with a start period of 600 s, so a slow download is not counted as a failure.

Because the cache lives in a named volume, later starts and `docker compose down` followed by `up` do not download the model again. Only `down -v` removes it. Follow the progress with `docker compose logs -f classifier-service` and wait for `model loaded; scheduler started`.

## URLs

| Service | URL | Notes |
|---|---|---|
| Classifier API | http://localhost:8080 | `POST /classify`, `GET /health`, `GET /ready`, `GET /metrics`, interactive docs at `/docs` |
| Prometheus | http://localhost:9090 | Target `classifier` under Status > Targets should be `UP` |
| Grafana | http://localhost:3000 | Login `admin` / `admin` (see `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD`). Dashboard "NLP Microbatching Classifier" is provisioned automatically |

## Trying the service

Wait until `/ready` returns 200:

```bash
curl -i http://localhost:8080/ready
```

Classify a comment:

```bash
curl -s -X POST http://localhost:8080/classify \
  -H 'Content-Type: application/json' \
  -d '{"comment": "Oh great, another brilliant plan from the city council."}'
```

Response:

```json
{"comment": "Oh great, another brilliant plan from the city council.", "label": "sarcasm or irony", "score": 0.71}
```

`score` is the score of the returned (top-ranked) label, between 0 and 1. The exact values depend on the model.

Error responses always have the body `{"detail": "<message>"}`:

| Status | Cause |
|---|---|
| 422 | Missing or invalid JSON, `comment` blank, or longer than `MAX_COMMENT_LENGTH` |
| 429 | Queue full (`MAX_QUEUE_SIZE`); the response has a `Retry-After` header |
| 500 | The model raised an error for the batch the request was in |
| 503 | Model still loading, or service shutting down |
| 504 | No result within `REQUEST_TIMEOUT_S` |

### Trigger a timeout-based dispatch

A single request never fills a batch, so it is dispatched when the batch window expires. Send one request and look at the metrics:

```bash
curl -s -X POST http://localhost:8080/classify -H 'Content-Type: application/json' \
  -d '{"comment": "I agree with the author."}'
curl -s http://localhost:8080/metrics | grep -E '^(batch_trigger_total|batch_size_(sum|count))'
```

`batch_trigger_total{reason="timeout"}` increases by 1 and `batch_size_sum` increases by 1. The request waited about `BATCH_WINDOW_MS` (200 ms by default) before inference started.

### Trigger a size-based dispatch

Send at least `MAX_BATCH_SIZE` (default 8) requests at the same time. The batch is dispatched as soon as it is full, without waiting for the window:

```bash
for i in $(seq 1 8); do
  curl -s -X POST http://localhost:8080/classify -H 'Content-Type: application/json' \
    -d "{\"comment\": \"Comment number $i about the new tram line.\"}" &
done; wait
curl -s http://localhost:8080/metrics | grep '^batch_trigger_total'
```

`batch_trigger_total{reason="size"}` increases by 1. If the shell starts the requests more than 200 ms apart (a slow machine), some of them may be dispatched by timeout instead; use more parallel requests (for example 16) or a larger `BATCH_WINDOW_MS` to see the size trigger reliably. The load test (below) produces both triggers.

## Configuration

Values are read from environment variables. Docker Compose fills them from `src/.env` and falls back to the defaults below. The service fails at startup with an error that names the setting if a value is invalid.

### Classifier service

| Variable | Default | Meaning |
|---|---|---|
| `MAX_BATCH_SIZE` | `8` | Number of queued comments that triggers immediate dispatch of a microbatch. Must be at least 1. |
| `BATCH_WINDOW_MS` | `200` | Safety-net window in milliseconds. A partial batch is dispatched this long after its first comment was taken from the queue. Must be greater than 0. |
| `MAX_QUEUE_SIZE` | `64` | Maximum number of comments waiting in the queue. A request arriving at a full queue gets HTTP 429. |
| `REQUEST_TIMEOUT_S` | `30` | Maximum time in seconds a request waits for its result. After that it gets HTTP 504 and its comment is skipped if still queued. |
| `MAX_COMMENT_LENGTH` | `2000` | Maximum accepted comment length in characters. Longer comments get HTTP 422. |
| `LABEL_SET` | `factual criticism,agreement,sarcasm or irony,off-topic comment,outrage or rant,disinformation or conspiracy` | Comma-separated candidate labels. Must contain 4 to 6 labels. |
| `MODEL_NAME` | `facebook/bart-large-mnli` | Hugging Face model id used for zero-shot classification. |
| `HF_HOME` | `/model-cache` | Hugging Face cache directory inside the container. `docker-compose.yml` fixes it to the named volume `model-cache`; it is listed in `.env.example` for documentation, and changing it in `.env` has no effect in Compose. |

### Grafana

| Variable | Default | Meaning |
|---|---|---|
| `GRAFANA_ADMIN_USER` | `admin` | Grafana admin user name. |
| `GRAFANA_ADMIN_PASSWORD` | `admin` | Grafana admin password. Change it if the host is reachable by others. |

### k6 load test (profile `loadtest`)

| Variable | Default | Meaning |
|---|---|---|
| `TARGET_URL` | `http://classifier-service:8080` | Base URL of the service under test. |
| `START_VUS` | `1` | Virtual users in the initial low-rate stage. |
| `PEAK_VUS` | `16` | Virtual users during ramp-up end and hold. |
| `START_DURATION` | `30s` | Length of the low-rate stage. |
| `RAMP_UP_DURATION` | `60s` | Length of the ramp-up stage. |
| `HOLD_DURATION` | `120s` | Length of the hold stage at `PEAK_VUS`. |
| `RAMP_DOWN_DURATION` | `30s` | Length of the ramp-down stage. |
| `THINK_TIME_S` | `0.1` | Pause in seconds between two requests of one virtual user. |
| `REQUEST_TIMEOUT` | `35s` | k6 client timeout per request (should exceed `REQUEST_TIMEOUT_S`). |
| `P95_THRESHOLD_MS` | `5000` | Pass/fail limit for p95 request latency in milliseconds. |
| `ERROR_RATE_THRESHOLD` | `0.01` | Pass/fail limit for the share of failed requests (0 to 1). |

## How microbatching works

The implementation is in `src/classifier-service/app/scheduler.py` (`MicrobatchScheduler`) and `app/main.py`.

1. **Queue and futures.** The `/classify` handler validates the request and calls `scheduler.submit(comment)`. `submit` creates an `asyncio.Future`, puts a `PendingItem(comment, future, enqueued_at)` on a bounded `asyncio.Queue` and awaits the future. Invalid comments never reach the queue.
2. **One scheduler task.** A single background task takes the first item from the queue. This starts the batch window.
3. **Collecting a batch.** The task takes further items from the queue until one of two things happens:
   - **Size trigger:** the batch holds `MAX_BATCH_SIZE` comments. The batch is dispatched immediately.
   - **Timeout trigger:** `BATCH_WINDOW_MS` has elapsed since the first item was taken. The batch is dispatched with whatever it holds at that moment (at least one comment).

   Items are taken in first-in-first-out order. Items whose future is already done (client timed out or disconnected) are skipped.
4. **Non-blocking inference.** The blocking `classify_batch` call of the Hugging Face pipeline runs through `loop.run_in_executor` on a `ThreadPoolExecutor` with one worker. The event loop stays free, so `/health`, `/ready`, `/metrics` and new `/classify` requests are served during inference. The single worker also guarantees that at most one batch is under inference at a time.
5. **Delivering results.** The engine returns one `(label, score)` per comment in input order. The scheduler resolves each comment's future with its own result. If the engine raises, every future of that batch receives the exception (HTTP 500), `inference_errors_total` increases, and the scheduler continues with the next batch.
6. **Admission control.** The queue is bounded by `MAX_QUEUE_SIZE`. A request that finds it full gets HTTP 429 with `Retry-After` instead of waiting without limit. Each request waits at most `REQUEST_TIMEOUT_S` (HTTP 504); on timeout the future is cancelled and the scheduler skips the comment.
7. **Graceful shutdown.** On SIGTERM the service stops accepting new classification requests (503), lets the batch under inference finish, fails requests still queued with 503, and exits.

The inference engine sits behind the `ClassifierEngine` interface (`app/inference.py`), so the tests replace the model with a fake and run without network access.

## Design decisions

### Trigger: size is primary, the time window is a safety net

The assignment asks for two triggers: the time window and the maximum batch size. A size-only trigger would leave a lone request waiting forever when traffic is low. Decision:

- **`MAX_BATCH_SIZE` is the primary trigger.** When enough comments are queued the batch goes out immediately, which gives the best throughput under load.
- **`BATCH_WINDOW_MS` is a safety net** (default 200 ms). It bounds the extra latency a comment can incur while waiting for companions, so single requests at low traffic still complete. Both values are configurable.

Both triggers are visible in the metric `batch_trigger_total{reason="size"|"timeout"}`.

### Decision Checklist

| Question | Value for this project |
|---|---|
| Interactive user experience? | Yes. A moderator or comment tool waits for the label, so responses must come back within seconds, and a fast error is better than a long wait. Hence the short 200 ms window, a bounded queue and a request timeout. |
| p95 latency objective | End-to-end p95 below 5 s on CPU at the load test's peak (16 concurrent users). This is the k6 threshold `P95_THRESHOLD_MS=5000`. It is a target and was not met on the test machine; see [Results on the test machine](#results-on-the-test-machine). |
| Queue limit | `MAX_QUEUE_SIZE=64` comments (8 full batches of the default size). At the limit the service answers 429 so clients can back off. `REQUEST_TIMEOUT_S=30` bounds the wait of any accepted request. |

Reasoning for the numbers: inference of one batch of 8 on CPU takes on the order of seconds, so a queue of 64 means a worst-case wait of several batches. Larger queues would only turn overload into timeouts. If the p95 objective is missed in your environment, lower `MAX_QUEUE_SIZE` or `PEAK_VUS`, or change the threshold.

## Metrics

All metrics are exposed at `GET http://localhost:8080/metrics` in the Prometheus text format and scraped by Prometheus every 5 s (job `classifier`). Histograms also expose the series `<name>_bucket`, `<name>_sum` and `<name>_count`; counters also expose a `<name>_created` series.

Latency histograms use the buckets 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60 seconds. `batch_size` has one bucket per size from 1 to `MAX_BATCH_SIZE`.

### Required metrics

| Metric | Type | Labels | Meaning | Interpretation |
|---|---|---|---|---|
| `comments_classified_total` | Counter | none | Comments classified successfully. | Use `rate()` for throughput. A flat line while requests arrive indicates errors or a stuck scheduler. |
| `batches_processed_total` | Counter | none | Microbatches processed by the inference engine (successful or failed). | Compare with `comments_classified_total`: the ratio is the average batch size. |
| `batch_size` | Histogram | none | Comments per processed batch. | Mostly full batches (at `MAX_BATCH_SIZE`) mean good use of the CPU. Batches of 1 or 2 mean low traffic or a window that is too short. |
| `batch_inference_duration_seconds` | Histogram | none | Duration of each engine call on a batch. | Pure model time. It grows with batch size; sudden increases point to CPU contention. |
| `batch_wait_time_seconds` | Histogram | none | Per comment: time from submission to the start of inference of its batch. | Includes the batch window and time spent behind earlier batches. Rising values while inference time stays flat mean the queue is building up. |
| `microbatch_queue_size` | Gauge | none | Comments currently in the queue. | Near 0: the service keeps up. Growing toward `MAX_QUEUE_SIZE`: overload, 429s follow. |
| `comments_classified_by_label_total` | Counter | `label` | Classified comments per assigned label. Initialized to 0 for every label in `LABEL_SET`. | Shows the label distribution. A sudden shift can indicate a change in the comment stream or a model problem. |

### Additional metrics

| Metric | Type | Labels | Meaning | Interpretation |
|---|---|---|---|---|
| `batch_trigger_total` | Counter | `reason` = `size`, `timeout` | Dispatched batches by trigger. | Mostly `size`: load is high and batches are full. Mostly `timeout`: load is low, requests pay the window delay for little batching gain. |
| `http_requests_total` | Counter | `endpoint`, `status` | Requests to `/classify` by HTTP status. | Status `200` share is the success rate. 422 are client errors, 429/504 overload, 500/503 service problems. |
| `http_request_duration_seconds` | Histogram | `endpoint` | End-to-end latency of `/classify` requests (queue wait plus inference). | The latency the client sees. Use its p95 for the latency objective. |
| `http_requests_in_flight` | Gauge | none | `/classify` requests currently being handled. | Roughly queue size plus the batch under inference. A value that keeps growing signals overload. |
| `requests_rejected_total` | Counter | `reason` = `queue_full`, `timeout` | Requests rejected with 429 (`queue_full`) or 504 (`timeout`). | Should be 0 in normal operation. Non-zero means the load exceeds capacity. |
| `inference_errors_total` | Counter | none | Batches whose inference failed. | Should be 0. Each increase fails every request of one batch with HTTP 500. |
| `model_loaded` | Gauge | none | 1 while the model is loaded, 0 otherwise. | 0 during the first-start download or after a failed load; `/ready` returns 503 meanwhile. |
| `classification_score` | Histogram | none | Top-label score of each classified comment. | Many scores near the lower buckets (about 0.2 to 0.4 with six labels) mean uncertain classifications. |

### How the metrics relate

- **Queue size and tail latency.** Every comment in the queue waits for the batches ahead of it. Approximate wait: (queued comments / `MAX_BATCH_SIZE`) x batch inference time. As `microbatch_queue_size` grows, `batch_wait_time_seconds` and the end-to-end p95 grow with it, and the p95 reaches the timeout once the queue is long enough. The bounded queue caps this: at `MAX_QUEUE_SIZE` the service rejects instead of letting latency grow.
- **Batch size and throughput.** The model call has a fixed cost per call plus a cost per comment, so larger batches classify more comments per second. Throughput (`comments_classified_total` rate) rises with the average batch size until the CPU is saturated. The price is latency: a comment waits for its batch to fill (at most `BATCH_WINDOW_MS`) and each call takes longer.
- **Errors and stability.** A stable service shows 200s only, a queue near 0 and `requests_rejected_total` and `inference_errors_total` flat. Rising 429s mean overload (the queue is full), rising 504s mean accepted requests do not finish in time, rising `inference_errors_total` means the model call itself fails. Rejections protect stability: they keep latency bounded for the requests that are accepted.

## Grafana dashboard

Grafana loads the Prometheus data source and the dashboard from `src/grafana/provisioning/` and `src/grafana/dashboards/classifier-dashboard.json` at startup, so no manual setup is needed. Open http://localhost:3000, then Dashboards > "NLP Microbatching Classifier". It refreshes every 5 s and shows the last 15 minutes. Every panel has a title, a unit and a description.

![Dashboard during a load test](docs/dashboard.png)

| Panel | Query | Unit | Interpretation |
|---|---|---|---|
| Comments per second | `rate(comments_classified_total[1m])` | ops | Throughput. It should follow the ramp of the load test and level off at the CPU capacity. |
| Batches per minute | `rate(batches_processed_total[1m])*60` | none | Number of model calls. With constant throughput, fewer batches per minute means larger batches. |
| Average batch size | `rate(batch_size_sum[1m])/rate(batch_size_count[1m])` | none | Close to `MAX_BATCH_SIZE` under load, close to 1 at low traffic. This is the batching efficiency. |
| p95 inference latency | `histogram_quantile(0.95, rate(batch_inference_duration_seconds_bucket[5m]))` | s | Model time per batch. Stable under steady load; higher with larger batches. |
| p95 batch wait time | `histogram_quantile(0.95, rate(batch_wait_time_seconds_bucket[5m]))` | s | Queueing delay. About the batch window at low load; grows when batches queue up behind each other. |
| Queue size | `microbatch_queue_size` | none | Backlog. Growth means arrivals exceed capacity; a plateau at `MAX_QUEUE_SIZE` means 429s. |
| Comments by label | `sum by (label)(rate(comments_classified_by_label_total[5m]))` | ops | Label distribution of the classified comments. With the load test sample set all six labels appear. |
| Batch trigger reasons | `sum by (reason)(rate(batch_trigger_total[5m]))` | ops | `size` dominates under load, `timeout` at low traffic. Shows whether the window or the batch size drives dispatch. |
| p95 request latency (end-to-end) | `histogram_quantile(0.95, sum by (le)(rate(http_request_duration_seconds_bucket[5m])))` | s | What clients experience (wait plus inference). Compare with the p95 objective of 5 s. |
| HTTP requests by status | `sum by (status)(rate(http_requests_total[5m]))` | reqps | Only `200` is healthy. 429 and 504 show overload, 500 and 503 show service problems. |
| Errors and rejections | `sum by (reason)(rate(requests_rejected_total[5m]))` and `rate(inference_errors_total[5m])` | ops | Should stay at 0. Any rise means the load exceeds capacity or inference fails. |
| In-flight requests | `http_requests_in_flight` | none | Concurrent `/classify` requests. Follows the number of load test users. |
| Model loaded | `model_loaded` | none | Red "No" while the model downloads or loads, green "Yes" when the service is ready. |

### Results on the test machine

The screenshot was taken during a load test with the default settings (`MAX_BATCH_SIZE=8`, `BATCH_WINDOW_MS=200`, up to 16 virtual users). The model runs on the CPU only (the stack has no GPU configured), and the machine used for the test has a slow CPU for a model of this size (`bart-large-mnli`, about 400 million parameters). Observed values at the peak:

| Indicator | Observed |
|---|---|
| Average batch size | 8 (full batches; the size trigger dominates) |
| Throughput | about 1.1 comments per second |
| p95 inference time per batch of 8 | about 9.5 s |
| p95 batch wait time | about 9.5 s (one batch under inference ahead of the next) |
| p95 end-to-end request latency | about 19 to 20 s |
| Queue size | stays at about 8 (one full batch waiting) |
| 429, 504 and inference errors | none |

The end-to-end p95 is therefore well above the 5 s objective from the [Decision Checklist](#decision-checklist), and with the default threshold k6 reports the latency threshold as failed. The cause is the inference time of the CPU, not the microbatching: a request waits for the batch ahead of it (about one inference duration) and then for its own batch (another inference duration), which gives the roughly 2 x 9.5 s seen in the end-to-end panel. All requests were still answered successfully, without rejections or timeouts.

On a faster CPU or a GPU the inference time drops and the 5 s objective becomes reachable. To make the load test pass on a slow machine, lower `PEAK_VUS` or raise `P95_THRESHOLD_MS`.

## Load test

The load test uses [k6](https://k6.io) (script `src/loadtest/script.js`). It is optional and runs as the Compose service `k6` behind the `loadtest` profile. It starts after the classifier passes its health check (model loaded).

Each virtual user posts random comments (German and English, two per default label) to `/classify`, then pauses `THINK_TIME_S`. The profile ramps virtual users: low-rate stage (`START_VUS` for `START_DURATION`), ramp-up to `PEAK_VUS` over `RAMP_UP_DURATION`, hold for `HOLD_DURATION`, ramp-down to 0 over `RAMP_DOWN_DURATION`. With the defaults the test lasts about four minutes. Thresholds make the run fail if p95 latency reaches `P95_THRESHOLD_MS` or the error rate reaches `ERROR_RATE_THRESHOLD`.

### Run

```bash
cd src
docker compose --profile loadtest up --build        # or: podman compose --profile loadtest up --build
```

Open the dashboard at http://localhost:3000 while it runs. The k6 end-of-test summary (in the `k6` container log) reports:

- end-to-end latency: `http_req_duration` (avg, p90, p95, max)
- requests per second: `http_reqs` rate
- error rate: `http_req_failed`
- pass or fail of the thresholds

If the stack is already running, start only the load test with `docker compose --profile loadtest run --rm k6`.

### Change the profile

Set the variables from the [k6 table](#k6-load-test-profile-loadtest) in `src/.env`, or pass them in the shell, for example:

```bash
PEAK_VUS=32 HOLD_DURATION=60s docker compose --profile loadtest up --build
```

To run k6 from the host instead of Compose: `k6 run -e TARGET_URL=http://localhost:8080 src/loadtest/script.js`.

### Baseline comparison: `MAX_BATCH_SIZE=1`

To see what microbatching gains, run the same load test with batching effectively off, then with the defaults, and compare.

1. Baseline: start with a batch size of 1 (every request is dispatched alone, immediately):

   ```bash
   cd src
   MAX_BATCH_SIZE=1 docker compose --profile loadtest up --build
   ```

   Note the k6 summary (p95 latency, requests per second, error rate) and the dashboard values. Then `docker compose --profile loadtest down`.
2. Batched: run again with the defaults (`MAX_BATCH_SIZE=8`):

   ```bash
   docker compose --profile loadtest up --build
   ```

3. Compare:

   | Indicator | Expected with `MAX_BATCH_SIZE=1` | Expected with `MAX_BATCH_SIZE=8` |
   |---|---|---|
   | Average batch size panel | 1 | close to 8 under load |
   | Comments per second | lower (one model call per comment) | higher (calls are shared) |
   | p95 request latency | grows quickly as the queue builds up | lower at the same load, as long as batches fill |
   | Queue size, 429 and 504 | earlier and more | later and fewer |

   The model is cached in the volume, so the second run does not download it again. On a CPU the gain depends on the machine; the comparison shows the trend, not fixed numbers.

## Running the tests

The tests use a fake inference engine and need neither the model nor network access:

```bash
cd src/classifier-service
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```
