// k6 load test for the comment classifier service.
//
// Run locally:   k6 run src/loadtest/script.js
// Run in Compose: docker compose --profile loadtest up --build
//
// All parameters come from environment variables (pass with `k6 run -e NAME=value`
// or through the environment of the k6 container). Defaults are in parentheses.
//
//   TARGET_URL            Base URL of the classifier service   (http://classifier-service:8080)
//   START_VUS             Virtual users in the low-rate stage  (1)
//   PEAK_VUS              Virtual users in hold stage          (16)
//   START_DURATION        Duration of the low-rate stage       (30s)
//   RAMP_UP_DURATION      Duration of the ramp-up stage        (60s)
//   HOLD_DURATION         Duration of the hold stage           (120s)
//   RAMP_DOWN_DURATION    Duration of the ramp-down stage      (30s)
//   THINK_TIME_S          Pause between requests per VU, in s  (0.1)
//   REQUEST_TIMEOUT       k6 client timeout per request        (35s)
//   P95_THRESHOLD_MS      Pass/fail limit for p95 latency, ms  (5000)
//   ERROR_RATE_THRESHOLD  Pass/fail limit for error rate 0-1   (0.01)
//
// Reported by the k6 end-of-test summary:
//   end-to-end latency  -> http_req_duration (avg, p90, p95, max)
//   requests per second -> http_reqs (rate)
//   error rate          -> http_req_failed (HTTP 4xx/5xx and network errors)

import http from 'k6/http';
import { check, sleep } from 'k6';

const TARGET_URL = (__ENV.TARGET_URL || 'http://classifier-service:8080').replace(/\/+$/, '');
const START_VUS = parseInt(__ENV.START_VUS || '1', 10);
const PEAK_VUS = parseInt(__ENV.PEAK_VUS || '16', 10);
const START_DURATION = __ENV.START_DURATION || '30s';
const RAMP_UP_DURATION = __ENV.RAMP_UP_DURATION || '60s';
const HOLD_DURATION = __ENV.HOLD_DURATION || '120s';
const RAMP_DOWN_DURATION = __ENV.RAMP_DOWN_DURATION || '30s';
const THINK_TIME_S = parseFloat(__ENV.THINK_TIME_S || '0.1');
const REQUEST_TIMEOUT = __ENV.REQUEST_TIMEOUT || '35s';
const P95_THRESHOLD_MS = parseInt(__ENV.P95_THRESHOLD_MS || '5000', 10);
const ERROR_RATE_THRESHOLD = parseFloat(__ENV.ERROR_RATE_THRESHOLD || '0.01');

// Sample comments (German and English), at least two per default label.
const SAMPLES = [
  // factual criticism
  { label: 'factual criticism', text: 'The article cites a 2019 study, but the sample size was only 40 people, so the conclusion is not supported.' },
  { label: 'factual criticism', text: 'Der Artikel nennt keine Quellen für die Zahlen zur Arbeitslosigkeit, und die Berechnung ist methodisch fragwürdig.' },
  // agreement
  { label: 'agreement', text: 'I completely agree with the author, this is exactly what needs to be said.' },
  { label: 'agreement', text: 'Genau meine Meinung, vielen Dank für diesen treffenden Kommentar!' },
  // sarcasm or irony
  { label: 'sarcasm or irony', text: 'Oh great, another brilliant plan from the city council. What could possibly go wrong?' },
  { label: 'sarcasm or irony', text: 'Na klar, noch eine Umfrage wird das Problem sicher sofort lösen. Genial.' },
  // off-topic comment
  { label: 'off-topic comment', text: 'Does anyone know a good recipe for sourdough bread?' },
  { label: 'off-topic comment', text: 'Hat jemand einen Tipp, wo man am Wochenende günstig Fahrräder reparieren lassen kann?' },
  // outrage or rant
  { label: 'outrage or rant', text: 'This is an absolute disgrace! I am sick of these idiots wasting our tax money!' },
  { label: 'outrage or rant', text: 'Das ist eine Frechheit! Ich bin so wütend, dass sie uns schon wieder für dumm verkaufen!' },
  // disinformation or conspiracy
  { label: 'disinformation or conspiracy', text: 'Wake up, people: the media is hiding that the vaccines contain microchips controlled by a secret elite.' },
  { label: 'disinformation or conspiracy', text: 'Die Wahrheit über die Chemtrails wird vor uns verschwiegen, die Regierung steckt dahinter und alle wissen es.' },
];

const PARAMS = {
  headers: { 'Content-Type': 'application/json' },
  timeout: REQUEST_TIMEOUT,
  tags: { endpoint: '/classify' },
};

export const options = {
  scenarios: {
    classify_ramp: {
      executor: 'ramping-vus',
      startVUs: START_VUS,
      gracefulRampDown: '30s',
      stages: [
        { duration: START_DURATION, target: START_VUS }, // low rate
        { duration: RAMP_UP_DURATION, target: PEAK_VUS }, // ramp up
        { duration: HOLD_DURATION, target: PEAK_VUS }, // hold
        { duration: RAMP_DOWN_DURATION, target: 0 }, // ramp down
      ],
    },
  },
  thresholds: {
    http_req_duration: [`p(95)<${P95_THRESHOLD_MS}`],
    http_req_failed: [`rate<${ERROR_RATE_THRESHOLD}`],
  },
};

export function setup() {
  // Fail fast with a clear message if the service is unreachable or the model is still loading.
  const res = http.get(`${TARGET_URL}/ready`);
  if (res.status !== 200) {
    throw new Error(`Service at ${TARGET_URL} is not ready (HTTP ${res.status}).`);
  }
}

export default function () {
  const sample = SAMPLES[Math.floor(Math.random() * SAMPLES.length)];
  const res = http.post(`${TARGET_URL}/classify`, JSON.stringify({ comment: sample.text }), PARAMS);

  check(res, {
    'status is 200': (r) => r.status === 200,
    'response has label and score': (r) => {
      if (r.status !== 200) return false;
      const body = r.json();
      return typeof body.label === 'string' && typeof body.score === 'number';
    },
  });

  sleep(THINK_TIME_S);
}
