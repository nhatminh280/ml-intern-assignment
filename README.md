# GCApp session risk scoring

A model trained on labelled app sessions, and a streaming pipeline that replays
`data/stream_sessions.csv`, scores every session and writes `session_id` + a risk score.

## How to run

**Prerequisites:** Python **3.12** (built and tested on 3.12; numpy/scipy pins need >= 3.12), `make`,
and internet access to install the pinned dependencies. Nothing else - no Docker, no services.
Everything is automated; there are no manual steps.

```bash
git clone https://github.com/nhatminh280/ml-intern-assignment.git && cd ml-intern-assignment
make setup      # creates .venv, installs requirements.txt (pinned versions)
make test       # optional: 33 tests, ~6 s
make run        # replays the stream through the pipeline (~1 s)
```

If your default `python3` is older than 3.12: `make setup PYTHON=python3.12`
(`make setup` stops with this hint if the version is too old).

`make train` is optional: the trained artifact `models/model.joblib` is committed. Re-training
reproduces the same numbers (checked in a clean `python:3.12` container).

**What you should see** (`make run`, final lines on stdout; progress/warnings go to stderr):

```
read=4430 scored=4430 degraded=6 alerts=235 dead_lettered=0
routes={'cold_start': 209, 'normal': 4006, 'bad_profile': 215} accounts_tracked=40
elapsed=1.07s throughput=4138.8/s
scoring ms/record p50=0.161 p95=0.189 | queue wait ms p50=223.6 p95=242.5
max queue depth=1000 producer blocked=0.67s
scored   -> outputs/scored.jsonl
dead-letter -> outputs/dead_letter.jsonl
```

`outputs/scored.jsonl` has one line per input record, in input order:

```json
{"session_id": "h_001243", "event_ts": "2026-09-01T01:24:07.593240Z", "risk_score": 0.603487, "route": "cold_start", "alert": true, "degraded": false, "issues": []}
```

`risk_score` is a probability in [0, 1] and `alert` is `risk_score >= threshold` for that `route`
(explained below). `outputs/dead_letter.jsonl` is empty for the provided stream (it has no
structurally broken records); it receives records that cannot be scored, with the reason.

Configuration (environment variables, all optional; see `src/gcapp_risk/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `GCAPP_REPLAY_RATE` | `0` | records/second, `0` = as fast as possible |
| `GCAPP_QUEUE_SIZE` | `1000` | bounded queue size (backpressure point) |
| `GCAPP_BATCH_SIZE` / `GCAPP_BATCH_WAIT_S` | `64` / `0.05` | micro-batch size / max wait |
| `GCAPP_MODEL_PATH` | `models/model.joblib` | model artifact |
| `GCAPP_STREAM_CSV`, `GCAPP_TRAIN_CSV` | `data/*.csv` | input files |
| `GCAPP_SCORED_OUT`, `GCAPP_DEAD_LETTER_OUT` | `outputs/*.jsonl` | output files (overwritten on each run) |

Other targets: `make clean`, `make help`. Exit codes of the pipeline: `0` ok, `1` bad input schema,
`2` model cannot be used, `130` interrupted (a summary is still printed).

## The model

### What the data looks like (it decides most of the design)

`analysis/01_data_audit.py` and `02_eval_design.py` reproduce these facts:

- 15,368 labelled sessions, 4.2% positive - but **583 of the 646 positives sit in just 6 of the 140
  accounts** (about 89% of those accounts' sessions). The other 134 "normal" accounts have 0.43%
  positives (63 in total).
- So a model can score well simply by recognising *which account* a session belongs to. That is
  the main trap in this data set, and it shapes the features and the evaluation.

### Raw columns -> features, and why

Seven session-level features, each chosen by looking at its signal **inside normal accounts**
(not only overall), because overall signal can be pure account identity:

| Raw column | Feature(s) | Why |
|---|---|---|
| `handshake_ms` | `log1p(handshake_ms)` | right-skewed; higher = riskier |
| `retry_count`, `sensor_consistency` | as is | strong in normal accounts too (consistency is empty ~4% of the time: median-imputed) |
| `sensor_payload` (JSON, one entry per sensor) | `n_sensors`, `mean_var`, `min_var` | fewer sensors and lower variance = riskier. Parsed defensively: truncated JSON -> NaN, not a crash |
| `granted_permissions` (`a;b;c`) | `n_perm` | count of grants; empty string = 0 grants (a valid value) |

Plus, for each account, a **running baseline** (account-relative features): the session's value
minus the mean of that account's *previous* sessions (needs >= 5 previous; otherwise 0 = "no deviation"):
`sensor_consistency`, `handshake_ms`, `retry_count`, `mean_var`, `n_perm`, `n_sensors`. Reason: each
account has its own normal level, and what is suspicious is a deviation from it. This is only
computable from the past, so training replays the data in `event_ts` order through the *same*
`AccountState` class the pipeline uses.

**Deliberately not used** (parsed, but excluded, with evidence in `analysis/02`):
- `event_ts` hour/day and `client_ua` app version: they separate the 6 bad accounts (active at night, app v6)
  but are *below chance inside normal accounts* (single-feature AUC 0.455 / 0.424) - account identity in disguise.
- `noise_a/b/c`, the `hour_of_day` column (uncorrelated with `event_ts`), `step_ratio`, categoricals: no signal.

`client_ua` has three formats and `event_ts` is ISO-8601; both are normalised by the parsers in
`features.py` and are still validated per record (a bad value is reported in `issues`).

### Model

Two logistic regressions behind a router (`scoring.py`):

```
session ──> has the account >= 5 previous sessions?
              no  ──────────────────────────────────> pooled model        route = cold_start
              yes ──> router (LR on the account's running mean consistency + log handshake,
                      no labels needed)
                        looks like a "bad" account ──> pooled model        route = bad_profile
                        looks normal ───────────────> normal-accounts model route = normal
```

- *pooled*: trained on all accounts. *normal*: trained only on the 134 normal accounts, because in a pooled
  fit the 6 bad accounts dominate the weights and the model learns "bad account" rather than "odd session".
- Which accounts count as "bad" is a **train-time label rule** (account positive rate > 50%); at serving the
  router has to infer it from behaviour, so no label is ever needed in the stream.
- Plain logistic regression, no hyperparameter search (the brief says not to). I tried gradient boosting during
  analysis: it overfits the 6 bad accounts and was worse on normal accounts.
- One alert threshold **per model** (their probabilities are on different scales), chosen as max-F1 on
  out-of-fold scores and frozen in the artifact: `normal` 0.119, `pooled` 0.432.

### How it was evaluated, and why

`StratifiedGroupKFold(5)` **grouped by `account_id`**, repeated with 5 seeds. The stream contains accounts
the model has never seen (40 accounts), so a random split would leak account identity and flatter the model.
Accuracy is not reported (a constant "not risky" scores 95.8%). Metrics are reported **twice**: overall,
and on normal accounts only, because the overall numbers mostly measure "is this one of the 6 bad
accounts". "Which accounts are bad" is recomputed from the training folds only.

Mean over 5 seeds (± std over seeds), metrics on the 134 normal accounts unless marked `_all`:

| | v1: one LR, 7 plain features | **this model** |
|---|---|---|
| AP (average precision) | 0.121 ± 0.006 | **0.168 ± 0.007** |
| precision at recall 30% | 0.082 ± 0.007 | **0.209 ± 0.024** |
| recall in the top 2% of scores | 0.333 ± 0.016 | **0.575 ± 0.013** |
| ROC-AUC | 0.898 | 0.923 |
| AP_all / ROC-AUC_all | 0.916 / 0.988 | 0.954 / 0.992 |

The prevalence (0.43%) puts a ceiling on precision regardless of the model: with AUC 0.90, precision at
recall 30% is about 0.12 by arithmetic alone; reaching 0.5 would need AUC ≈ 0.96
(`analysis/04_account_baseline.py`, section A). So the target is a better ranking, not high precision.

At the frozen thresholds, out-of-fold (`analysis/03_threshold_check.py`):

| route | share of sessions | positive rate | precision | recall |
|---|---|---|---|---|
| normal | 90% | 0.4% | 0.27 | 0.36 |
| bad_profile | 5% | 74% | 0.95 | 0.98 |
| cold_start | 5% | 4.7% | 0.75 | 0.79 |

### Robustness checks on splits the model was not chosen with (`analysis/06_robustness.py`)

The grouped CV above is what I used to pick v2, so I re-tested v1 vs v2 on two other partitions:

- **Time split** (fit on the earliest 50/60/70% of sessions, test on the rest, normal accounts only; thresholds
  re-derived from CV inside the early part only). v2 stays ahead: AP 0.22-0.27 vs v1 0.08-0.09, precision at
  recall 30% 0.23 vs 0.04-0.07, recall in the top 2% 0.56-0.59 vs 0.18-0.26. With the early-part thresholds the
  late normal-account alerts have precision 0.24-0.29 and recall 0.17-0.27 (somewhat lower recall than in CV).
- **Leave-one-bad-account-out** (6 folds, each hides one bad account entirely). The router sent 94-96% of the
  hidden account's sessions to the bad-account model, none to the normal model (the rest are its first 5
  sessions: cold start), and the share of its positives caught at the frozen threshold is 0.91-1.00 (v1: 0.83-0.99).
  On the normal accounts under this partition: AP 0.167 vs 0.117, precision at recall 30% 0.216 vs 0.081.

Limits: these use the same 63 normal-account positives (24-36 of them in each late window), so they show
the gain is not an artefact of one fold layout, not that it is independent evidence; and the leave-one-out
thresholds were chosen using all accounts, so that recall is mildly optimistic.

### What I expect on new data

- Sessions of accounts that behave like the 6 known bad accounts: very good (precision/recall ≈ 0.9+).
  Hiding each of the 6 in turn, the model still caught 91-100% of its positives, so it generalises across
  *these* accounts; but "6 accounts" is the whole evidence, and a *new kind* of bad account may be missed.
- Sessions of normal accounts: a **weak but real** ranking - average precision roughly **0.12-0.20**
  (prevalence 0.4%, i.e. about 30-40x better than random), and at the frozen threshold precision roughly
  **0.15-0.3** with recall **0.2-0.4**. Treat the alerts there as "worth a look", not as verdicts.

### What I am least confident about

1. **Only 63 positives in normal accounts.** Every normal-account number above rests on them; the 5 seeds
   change fold assignment, not the data, so their agreement is not independent evidence.
2. **Forking paths.** I chose the account-relative feature family *after* looking at how the 63 positives behave,
   and then chose the pooled model's inputs by the same CV (7 plain inputs: AP 0.140; 7 + relative: 0.168).
   The gain from v1 to v2 is probably real (large, consistent, mechanism makes sense) but probably somewhat
   overstated.
3. **The router.** It is a heuristic on two running means; it sends 2 of the 40 stream accounts to the bad path.
   If a normal account drifts, or a bad account is quiet, it is routed wrongly. Wrong route = the other model's score.
4. **Synthetic data.** The relationships here may not exist in real traffic; I can only say what holds in this set.
5. **Serving order.** The baseline uses arrival order; training used event-time order. Equal for this stream
   (sorted by `event_ts`), not under late or out-of-order events.

## The pipeline

Mermaid diagrams of the data flow, the path of one record, the account baseline and training: [docs/diagrams.md](docs/diagrams.md) (written in Vietnamese).

```
stream_sessions.csv ──> producer thread ──> bounded queue ──> scorer ──> outputs/scored.jsonl
 (csv.DictReader,        (rate limit,        (backpressure)   │   │      session_id, risk_score, route,
  strings, never          always ends with                    │   │      alert, degraded, issues
  crashes on a row)       a sentinel)                         │   └────> outputs/dead_letter.jsonl
                                                              │          line, reason, raw record
                                                 per micro-batch (<= 64 records or 50 ms):
                                                  1. structural check  -> dead letter
                                                  2. per-field issues  -> `issues`, `degraded`
                                                  3. featurize ONCE, in arrival order (AccountState)
                                                  4. router + pooled/normal model -> score, alert
```

### Why this design, and what I traded away

- **Producer / bounded queue / scorer in one process, two threads.** It is the smallest structure that has
  real backpressure and keeps reading separate from scoring, so a slow scorer can be demonstrated and tested
  (`tests/test_pipeline.py`). Traded away: parallelism (one scorer) and durability (nothing is persisted between
  the queue and the output). The replay is deterministic, so a crash is recovered by re-running.
- **Micro-batches** (64 records / 50 ms): scoring cost per record drops a lot versus one call per record
  (0.16 ms/record) while latency stays at tens of milliseconds when the stream is live.
- **One artifact, one feature code path.** `features.featurize` is used by training and by the pipeline. The
  trained artifact is a single pickled `RoutedModel` (three sklearn pipelines) plus metadata. Training reads the CSV
  as strings exactly as the stream reader does, and a test asserts the string path equals the pandas path
  (`tests/test_skew.py`) - the usual train/serve skew bug.
- **The model is stateful** (running per-account means, in memory). That is the price of the
  account-relative features: the pipeline now has ordering and restart semantics that v1 (a pure function of one
  row) did not. I took it because it more than doubles precision at 30% recall on normal accounts (0.08 -> 0.21); v1 is in git
  history (`a7da7a0`) if simplicity matters more.

### How the artifact gets from training into the pipeline

`make train` writes `models/model.joblib` (+ readable `models/model_meta.json`: feature lists, sklearn/python
versions, CV metrics, thresholds, per-route precision/recall) and it is **committed**, so `make run` works
without training. At start-up the pipeline loads it and verifies: file exists and unpickles; feature list,
state fields and history length in the artifact equal what the code defines (otherwise: "retrain"); a smoke
test scores synthetic rows through the router and **both** models. sklearn-version mismatch is a warning.

### How it behaves under failure

| Situation | Behaviour |
|---|---|
| A field is unusable (`handshake_ms="N/A"`, truncated payload, `retry_count="-"`) | Record is **still scored** from imputed features, marked `degraded: true`, fields listed in `issues`. 6 such records in the stream. |
| `event_ts` / `client_ua` unusable (not model inputs) | Scored normally; listed in `issues`, not `degraded` (2 in the stream). |
| Blank `account_id` | Scored by the pooled model without an account baseline (route `cold_start`), `degraded`. |
| Structurally broken: blank `session_id`, too few / too many fields, CSV parse error | Written to `dead_letter.jsonl` with a reason; the stream continues; state untouched. |
| Scoring raises on a batch | The batch is retried record by record: one poison record costs one record. State is advanced **once**, before scoring, so a retry cannot double count (tested). |
| Score is NaN/inf | Dead letter (`non_finite_score`); never emitted. |
| Model missing, corrupt, or out of sync with the code | **Refuses to start**, exit code 2, message says what to do. Scoring with a guess would be worse than not scoring. |
| Input file lacks required columns | Exit code 1 with the missing column names, before any output is written. |
| Consumer slower than the producer | The queue is bounded, the producer **blocks** (no drops, no unbounded memory); blocked time and max queue depth are in the summary (tested with an artificially slow scorer). |
| Ctrl+C | Stops cleanly, prints the summary. |

### What I would do at 100x volume, or with more time

- **Partition by `account_id`** (e.g. Kafka key) and run several scorers; per-account order is all the state needs.
  Move the account state to a keyed store (Redis / RocksDB) with a TTL, since today it grows with the number of accounts.
- **Checkpoint the state.** Today a restart makes every account cold (they fall back to the pooled model, which
  degrades gracefully but loses the precision gain).
- Replace the CSV replay with a real source, at-least-once delivery with idempotent writes keyed by `session_id`,
  and a dead-letter *topic* with a replay tool.
- Vectorised / ONNX scoring if per-record cost mattered; at 0.16 ms/record it does not yet.
- Handle late events explicitly (event-time watermarks) instead of assuming arrival order = event order.

### What it would need before production

Monitoring (score distribution, route mix, alert rate, degraded/dead-letter rate, queue depth, lag) with alerts;
drift checks on features and on the router's bad/normal split; a model registry with versioned artifacts and
rollback; labelled feedback to re-measure precision (the 6-bad-account structure must be re-checked on real
data); authentication/PII review of inputs and outputs; load and chaos tests; a decision on thresholds with the
people who will work the alerts (they are max-F1 here, an alert *budget* is probably the right production knob).

## Assumptions

- The label is "risky session"; the README treats a higher `risk_score` as riskier and `alert` as the decision.
- An account is "bad" at training time when more than half of its sessions are positive; this only affects
  training and evaluation, never serving.
- The stream is ordered by `event_ts` (it is, in the provided file); arrival order defines "previous sessions".
- Empty `sensor_consistency` / `battery_level` are legitimate missing values (4-7% in clean data), not defects.
- Outputs are overwritten on every run; replay is as-fast-as-possible unless `GCAPP_REPLAY_RATE` is set.

## Repository map

```
src/gcapp_risk/   features.py (parsers + featurize)  account_state.py  scoring.py (router + models)
                  train.py (CV, thresholds, artifact)  pipeline.py (stream)  config.py
analysis/         01 audit · 02 evaluation design · 03 threshold check · 04 account-baseline research · 05 v2 gate · 06 robustness
tests/            parsers, train/serve skew, account state, pipeline failure modes
models/           model.joblib (committed artifact), model_meta.json
data/ outputs/    inputs / generated outputs
```
