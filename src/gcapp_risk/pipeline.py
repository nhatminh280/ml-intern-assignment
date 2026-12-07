"""Streaming pipeline: `python -m gcapp_risk.pipeline` (or `make run`).

    stream_sessions.csv --> producer thread --> bounded queue --> scorer (micro-batches)
                                                                    |--> outputs/scored.jsonl
                                                                    '--> outputs/dead_letter.jsonl

The scorer keeps one AccountState (running per-account means, in memory). Each micro-batch is
featurized once, in arrival order, so a record sees the sessions before it and never itself; the
routed model then picks the pooled or the normal-account model per record (see scoring.py).

Failure policy
  * Unusable field in a record (e.g. handshake_ms="N/A", truncated payload): the record is still
    scored from imputed features and flagged `degraded` with the offending fields in `issues`.
    A bad event_ts is listed in `issues` but is not `degraded` (the model does not use it).
  * Structurally broken record (missing/blank session_id, too few/many fields, CSV parse error,
    scoring exception, non-finite score): written to the dead-letter file with a reason; the
    stream continues.
  * A batch that fails to score is retried record by record, so one poison record costs one record.
    The account state is advanced exactly once per record (featurize happens before, not inside, the
    retry), so a retry never double-counts a session.
  * Blank account_id: scored by the pooled model without an account baseline, listed in `issues`,
    `degraded`.
  * Model missing / corrupt / out of sync with the code: refuse to start (exit code 2).
  * Slow scorer: the queue is bounded, so the producer blocks (no drops, no unbounded memory).
Re-running overwrites the output files.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import queue
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config, features

log = logging.getLogger("gcapp_risk.pipeline")

_SENTINEL = object()
_EXTRA = "__extra__"  # DictReader key for fields beyond the header
REQUIRED_COLUMNS = ["session_id", "account_id", "event_ts", "sensor_payload", "granted_permissions", "client_ua",
                    *features.NUMERIC_COLS]
LOG_EVERY = 1000


class ModelLoadError(RuntimeError):
    """The model artifact cannot be used; the pipeline must not start."""


class SchemaError(RuntimeError):
    """The input file does not have the columns the model needs."""


# ------------------------------------------------------------------ model loading
def _smoke_row() -> dict:
    row = {c: "1" for c in features.NUMERIC_COLS}
    row.update(account_id="smoke_acct", event_ts="2026-10-04T05:24:22Z", sensor_payload='{"gyro":{"mean":0,"var":1,"n":30}}',
               granted_permissions="sms;camera", client_ua="gcapp-5.9.5-STABLE os_a", session_id="smoke")
    return row


def load_model(path: Path):
    """Load and verify the artifact. Raises ModelLoadError with an actionable message."""
    if not path.exists():
        raise ModelLoadError(f"model artifact not found: {path} (run `make train`)")
    try:
        art = joblib.load(path)
        model, meta = art["model"], art["meta"]
        thresholds = {k: float(v["value"]) for k, v in meta["thresholds"].items()}
    except Exception as e:  # unpickling can fail in many ways; all of them mean "do not start"
        raise ModelLoadError(f"cannot load model artifact {path}: {type(e).__name__}: {e}") from e
    expected = {"features": features.ALL_FEATURES, "state_fields": features.STATE_FIELDS,
                "min_history": features.MIN_HISTORY}
    for key, want in expected.items():
        if meta.get(key) != want:
            raise ModelLoadError(f"artifact was trained with {key}={meta.get(key)} but the code now defines "
                                 f"{want}; retrain with `make train`")
    if set(thresholds) != {"normal", "pooled"}:
        raise ModelLoadError(f"artifact thresholds {sorted(thresholds)} do not match the routes")
    if meta.get("sklearn_version") != sklearn.__version__:
        log.warning("artifact trained with scikit-learn %s, running %s", meta.get("sklearn_version"),
                    sklearn.__version__)
    try:  # end-to-end smoke test: enough rows of one account to leave cold start, every sub-model called
        smoke = features.featurize(pd.DataFrame([_smoke_row()] * (features.MIN_HISTORY + 2)), features.new_state())
        _, scores = model.predict(smoke)
        direct = [model.pooled.predict_proba(smoke[model.pooled_cols])[:, 1],
                  model.normal.predict_proba(smoke[model.normal_cols])[:, 1], scores]
        warm = smoke[features.PROFILE_FEATURES].dropna()
        direct.append(model.router.predict_proba(warm)[:, 1])
        if len(warm) == 0 or not all(np.isfinite(d).all() and ((d >= 0) & (d <= 1)).all() for d in direct):
            raise ValueError("smoke scores missing or out of range")
    except Exception as e:
        raise ModelLoadError(f"model failed its smoke test: {type(e).__name__}: {e}") from e
    return model, meta, thresholds


def _check_header(path: Path) -> None:
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            header = next(csv.reader(f), [])
    except OSError as e:
        raise SchemaError(f"cannot read stream file {path}: {e}") from e
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise SchemaError(f"stream file {path} is missing required columns: {missing}")


# ------------------------------------------------------------------ producer
def _put(q: queue.Queue, item, stop: threading.Event, stats: dict) -> None:
    """Blocking put that stays interruptible and measures time spent blocked (backpressure)."""
    try:
        q.put_nowait(item)
        return
    except queue.Full:
        pass
    t0 = time.monotonic()
    while not stop.is_set():
        try:
            q.put(item, timeout=0.2)
            break
        except queue.Full:
            continue
    stats["producer_blocked_s"] += time.monotonic() - t0


def produce(path: Path, q: queue.Queue, stop: threading.Event, stats: dict, rate: float) -> None:
    """Replay the CSV into the queue. Always ends the stream with a sentinel."""
    delay = 1.0 / rate if rate > 0 else 0.0
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f, restkey=_EXTRA)
            it = iter(reader)
            while not stop.is_set():
                try:
                    item = ("row", reader.line_num + 1, next(it))
                except StopIteration:
                    break
                except csv.Error as e:
                    item = ("error", reader.line_num, f"csv_error: {e}")
                _put(q, (*item, time.monotonic()), stop, stats)
                stats["read"] += 1
                if delay:
                    time.sleep(delay)
    except Exception as e:  # unreadable file mid-stream etc.
        stats["producer_error"] = f"{type(e).__name__}: {e}"
        log.error("producer stopped: %s", stats["producer_error"])
    finally:
        _put(q, _SENTINEL, stop, stats)


# ------------------------------------------------------------------ scorer
def _structural_problem(row: dict) -> str | None:
    if _EXTRA in row:
        return "too_many_fields"
    if any(v is None for v in row.values()):
        return "too_few_fields"
    if not str(row.get("session_id", "")).strip():
        return "missing_session_id"
    return None


def _predict(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Stateless and retryable: featurized rows -> (route, score)."""
    return model.predict(X)


def _take_batch(q: queue.Queue, producer: threading.Thread, batch_size: int, wait_s: float):
    """Block for the first item, then fill the batch for at most `wait_s`. Returns (items, finished)."""
    items, deadline = [], None
    while len(items) < batch_size:
        try:
            timeout = 0.5 if not items else max(deadline - time.monotonic(), 0.0)
            item = q.get(timeout=timeout)
        except queue.Empty:
            if items:
                break
            if not producer.is_alive() and q.empty():
                return items, True
            continue
        if item is _SENTINEL:
            return items, True
        items.append(item)
        if deadline is None:
            deadline = time.monotonic() + wait_s
    return items, False


def _dead(out, stats: dict, line: int, reason: str, raw) -> None:
    stats["dead_lettered"] += 1
    log.warning("dead-letter line %s: %s", line, reason)
    out.write(json.dumps({"line": line, "reason": reason, "raw": raw}, default=str) + "\n")


def score_loop(q, producer, model, thresholds, state, scored_out, dead_out, stats, batch_size, wait_s) -> None:
    done = False
    while not done:
        items, done = _take_batch(q, producer, batch_size, wait_s)
        if not items:
            continue
        stats["max_queue_depth"] = max(stats["max_queue_depth"], q.qsize() + len(items))
        batch_start = time.monotonic()

        ready = []  # (line, row, issues, enqueue_time)
        for kind, line, payload, t_enq in items:
            if kind == "error":
                _dead(dead_out, stats, line, payload, None)
                continue
            problem = _structural_problem(payload)
            if problem:
                _dead(dead_out, stats, line, problem, payload)
                continue
            ready.append((line, payload, features.record_issues(payload), t_enq))
        if not ready:
            continue

        t0 = time.perf_counter()
        try:  # advances `state` for every record in the batch, in arrival order, exactly once
            X = features.featurize(pd.DataFrame([r for _, r, _, _ in ready]), state)
        except Exception as e:
            for line, row, _, _ in ready:
                _dead(dead_out, stats, line, f"featurize_error: {type(e).__name__}: {e}", row)
            continue
        try:
            routes, scores = _predict(model, X)
            results = list(zip(routes, scores))
        except Exception as e:
            log.warning("batch of %d failed (%s: %s); retrying record by record", len(ready),
                        type(e).__name__, e)
            results = []
            for i in range(len(ready)):
                try:
                    r1, s1 = _predict(model, X.iloc[[i]])
                    results.append((r1[0], s1[0]))
                except Exception as e1:
                    results.append(e1)
        per_record_ms = (time.perf_counter() - t0) * 1000 / len(ready)

        for (line, row, issues, t_enq), res in zip(ready, results):
            p = res
            if isinstance(p, Exception):
                _dead(dead_out, stats, line, f"scoring_error: {type(p).__name__}: {p}", row)
                continue
            route, p = p[0], float(p[1])
            if not math.isfinite(p):
                _dead(dead_out, stats, line, "non_finite_score", row)
                continue
            degraded = any(i in features.MODEL_INPUT_FIELDS for i in issues)
            alert = p >= thresholds["normal" if route == "normal" else "pooled"]
            scored_out.write(json.dumps({
                "session_id": row["session_id"], "event_ts": row["event_ts"], "risk_score": round(p, 6),
                "route": route, "alert": alert, "degraded": degraded, "issues": issues}) + "\n")
            stats["routes"][route] = stats["routes"].get(route, 0) + 1
            stats["scored"] += 1
            stats["degraded"] += degraded
            stats["alerts"] += alert
            stats["queue_wait_ms"].append((batch_start - t_enq) * 1000)
            stats["score_ms"].append(per_record_ms)
            if issues:
                log.warning("line %s session %s issues=%s degraded=%s", line, row["session_id"], issues, degraded)
        scored_out.flush()
        dead_out.flush()
        total = stats["scored"] + stats["dead_lettered"]
        if total // LOG_EVERY != (total - len(items)) // LOG_EVERY:
            log.info("processed %d records", total)


# ------------------------------------------------------------------ orchestration
def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def run(stream_csv=None, model_path=None, scored_out=None, dead_letter_out=None, rate=None,
        queue_size=None, batch_size=None, batch_wait_s=None) -> dict:
    """Run the whole pipeline to completion and return the summary dict."""
    stream_csv = Path(stream_csv or config.STREAM_CSV)
    model_path = Path(model_path or config.MODEL_PATH)
    scored_out = Path(scored_out or config.SCORED_OUT)
    dead_letter_out = Path(dead_letter_out or config.DEAD_LETTER_OUT)
    rate = config.REPLAY_RATE if rate is None else rate
    queue_size = queue_size or config.QUEUE_SIZE
    batch_size = batch_size or config.BATCH_SIZE
    batch_wait_s = config.BATCH_WAIT_S if batch_wait_s is None else batch_wait_s

    model, meta, thresholds = load_model(model_path)  # fail fast, before touching any output
    _check_header(stream_csv)
    log.info("model loaded (trained %s, thresholds %s); replaying %s", meta.get("trained_at"), thresholds,
             stream_csv)

    stats = {"read": 0, "scored": 0, "degraded": 0, "alerts": 0, "dead_lettered": 0, "max_queue_depth": 0,
             "producer_blocked_s": 0.0, "queue_wait_ms": [], "score_ms": [], "interrupted": False, "routes": {}}
    state = features.new_state()
    stop = threading.Event()
    q: queue.Queue = queue.Queue(maxsize=queue_size)
    scored_out.parent.mkdir(parents=True, exist_ok=True)
    dead_letter_out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    producer = threading.Thread(target=produce, args=(stream_csv, q, stop, stats, rate), daemon=True)
    with open(scored_out, "w", encoding="utf-8") as s_out, open(dead_letter_out, "w", encoding="utf-8") as d_out:
        producer.start()
        try:
            score_loop(q, producer, model, thresholds, state, s_out, d_out, stats, batch_size, batch_wait_s)
        except KeyboardInterrupt:
            stats["interrupted"] = True
            log.warning("interrupted; writing summary")
        finally:
            stop.set()
            producer.join(timeout=5)
    elapsed = time.monotonic() - started
    summary = {k: stats[k] for k in ("read", "scored", "degraded", "alerts", "dead_lettered", "max_queue_depth",
                                      "interrupted", "routes")}
    summary["accounts_tracked"] = len(state)
    summary.update(
        elapsed_s=round(elapsed, 2), throughput_per_s=round(stats["scored"] / elapsed, 1) if elapsed else 0.0,
        score_ms_p50=round(_pct(stats["score_ms"], 50), 3), score_ms_p95=round(_pct(stats["score_ms"], 95), 3),
        queue_wait_ms_p50=round(_pct(stats["queue_wait_ms"], 50), 1),
        queue_wait_ms_p95=round(_pct(stats["queue_wait_ms"], 95), 1),
        producer_blocked_s=round(stats["producer_blocked_s"], 2), producer_error=stats.get("producer_error"),
        scored_file=str(scored_out), dead_letter_file=str(dead_letter_out))
    return summary


def format_summary(s: dict) -> str:
    return (
        f"read={s['read']} scored={s['scored']} degraded={s['degraded']} alerts={s['alerts']} "
        f"dead_lettered={s['dead_lettered']}{' (INTERRUPTED)' if s['interrupted'] else ''}\n"
        f"routes={s['routes']} accounts_tracked={s['accounts_tracked']}\n"
        f"elapsed={s['elapsed_s']}s throughput={s['throughput_per_s']}/s\n"
        f"scoring ms/record p50={s['score_ms_p50']} p95={s['score_ms_p95']} | "
        f"queue wait ms p50={s['queue_wait_ms_p50']} p95={s['queue_wait_ms_p95']}\n"
        f"max queue depth={s['max_queue_depth']} producer blocked={s['producer_blocked_s']}s\n"
        f"scored   -> {s['scored_file']}\ndead-letter -> {s['dead_letter_file']}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    try:
        summary = run()
    except ModelLoadError as e:
        log.error("%s", e)
        return 2
    except SchemaError as e:
        log.error("%s", e)
        return 1
    print(format_summary(summary))
    if summary["producer_error"]:
        return 1
    return 130 if summary["interrupted"] else 0


if __name__ == "__main__":
    sys.exit(main())
