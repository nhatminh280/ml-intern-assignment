"""Pipeline acceptance tests: real stream end to end, synthetic structural failures, bad models."""
import csv
import json
import math

import joblib
import pytest

from gcapp_risk import config, features, pipeline


def _jsonl(path):
    # parse_constant makes NaN/Infinity (invalid JSON) raise instead of being silently accepted
    def boom(x):
        raise ValueError(f"non-finite constant {x} in output")
    return [json.loads(line, parse_constant=boom) for line in open(path) if line.strip()]


def _run(tmp_path, stream=None, **kw):
    return pipeline.run(stream_csv=stream, scored_out=tmp_path / "scored.jsonl",
                        dead_letter_out=tmp_path / "dead.jsonl", **kw)


def test_real_stream_end_to_end(tmp_path):
    summary = _run(tmp_path)
    scored = _jsonl(tmp_path / "scored.jsonl")

    with open(config.STREAM_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    expected_degraded = sum(any(i in features.MODEL_INPUT_FIELDS for i in features.record_issues(r)) for r in rows)

    assert len(scored) == len(rows) == 4430
    assert [s["session_id"] for s in scored] == [r["session_id"] for r in rows]  # each once, in order
    assert summary["dead_lettered"] == 0 and _jsonl(tmp_path / "dead.jsonl") == []
    assert summary["degraded"] == expected_degraded == 6  # 8 defective records, 2 are event_ts only
    assert all(math.isfinite(s["risk_score"]) and 0 <= s["risk_score"] <= 1 for s in scored)
    assert {s["route"] for s in scored} == {"cold_start", "normal", "bad_profile"}
    ts_only = [s for s in scored if s["issues"] == ["event_ts"]]
    assert len(ts_only) == 2 and not any(s["degraded"] for s in ts_only)


def _write_csv(path, rows, header):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def real_rows():
    with open(config.STREAM_CSV, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        return header, [next(r) for _ in range(4)]


def test_structural_failures_go_to_dead_letter_and_stream_continues(tmp_path, real_rows):
    header, (good1, short_src, extra_src, good2) = real_rows
    sid = header.index("session_id")
    blank = list(good1)
    blank[sid] = "  "
    rows = [good1, short_src[:5], extra_src + ["surprise"], blank, good2]
    path = tmp_path / "in.csv"
    _write_csv(path, rows, header)

    summary = _run(tmp_path, stream=path, batch_size=2)
    scored = _jsonl(tmp_path / "scored.jsonl")
    dead = _jsonl(tmp_path / "dead.jsonl")

    assert [s["session_id"] for s in scored] == [good1[sid], good2[sid]]  # good2 arrives AFTER the bad ones
    assert sorted(d["reason"] for d in dead) == ["missing_session_id", "too_few_fields", "too_many_fields"]
    assert summary["read"] == 5 and summary["scored"] == 2 and summary["dead_lettered"] == 3


def test_poison_record_only_costs_one_record(tmp_path, real_rows, monkeypatch):
    header, rows = real_rows
    sid = header.index("session_id")
    rows = [list(r) for r in rows]
    rows[1][sid] = "x_poison"
    rows[1][header.index("retry_count")] = "12345"  # marker visible in the featurized matrix
    path = tmp_path / "in.csv"
    _write_csv(path, rows, header)

    real_predict = pipeline._predict

    def flaky(model, X):
        if (X["retry_count"] == 12345).any():
            raise RuntimeError("boom")
        return real_predict(model, X)

    monkeypatch.setattr(pipeline, "_predict", flaky)
    _run(tmp_path, stream=path, batch_size=64, batch_wait_s=0.2)  # all 4 rows land in ONE batch
    scored = [s["session_id"] for s in _jsonl(tmp_path / "scored.jsonl")]
    dead = _jsonl(tmp_path / "dead.jsonl")

    assert scored == [rows[0][sid], rows[2][sid], rows[3][sid]]
    assert len(dead) == 1 and dead[0]["reason"].startswith("scoring_error: RuntimeError")


def test_retry_after_batch_failure_does_not_double_count_account_state(tmp_path, monkeypatch):
    """Same account, 12 rows. Scores of all rows but the poisoned one must equal an undisturbed run."""
    with open(config.STREAM_CSV, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        acct = header.index("account_id")
        all_rows = list(reader)
    busiest = max({r[acct] for r in all_rows}, key=lambda a: sum(r[acct] == a for r in all_rows))
    rows = [r for r in all_rows if r[acct] == busiest][:12]
    assert len(rows) == 12
    sid, rc = header.index("session_id"), header.index("retry_count")
    rows[8][rc] = "12345"
    path = tmp_path / "in.csv"
    _write_csv(path, rows, header)

    _run(tmp_path, stream=path, batch_size=64, batch_wait_s=0.2)
    clean = {s["session_id"]: s["risk_score"] for s in _jsonl(tmp_path / "scored.jsonl")}

    real_predict = pipeline._predict

    def flaky(model, X):
        if (X["retry_count"] == 12345).any() and len(X) > 1:
            raise RuntimeError("boom")  # whole batch fails, per-record retry succeeds
        return real_predict(model, X)

    monkeypatch.setattr(pipeline, "_predict", flaky)
    _run(tmp_path, stream=path, batch_size=64, batch_wait_s=0.2)
    retried = {s["session_id"]: s["risk_score"] for s in _jsonl(tmp_path / "scored.jsonl")}
    assert len(clean) == 12 and retried == clean


def test_blank_account_id_is_scored_cold_start_and_degraded(tmp_path, real_rows):
    header, rows = real_rows
    rows = [list(r) for r in rows[:2]]
    rows[0][header.index("account_id")] = "  "
    path = tmp_path / "in.csv"
    _write_csv(path, rows, header)
    summary = _run(tmp_path, stream=path)
    first = _jsonl(tmp_path / "scored.jsonl")[0]
    assert summary["scored"] == 2 and summary["dead_lettered"] == 0
    assert first["route"] == "cold_start" and first["degraded"] and first["issues"] == ["account_id"]


def test_missing_model_refuses_to_start(tmp_path):
    with pytest.raises(pipeline.ModelLoadError, match="not found"):
        _run(tmp_path, model_path=tmp_path / "nope.joblib")


def test_corrupt_model_refuses_to_start(tmp_path):
    bad = tmp_path / "model.joblib"
    bad.write_bytes(b"this is not a pickle")
    with pytest.raises(pipeline.ModelLoadError, match="cannot load"):
        _run(tmp_path, model_path=bad)


def test_model_out_of_sync_with_feature_code_refuses_to_start(tmp_path):
    art = joblib.load(config.MODEL_PATH)
    art["meta"]["features"] = art["meta"]["features"][:-1]
    stale = tmp_path / "stale.joblib"
    joblib.dump(art, stale)
    with pytest.raises(pipeline.ModelLoadError, match="retrain"):
        _run(tmp_path, model_path=stale)


def test_missing_columns_fail_fast(tmp_path, real_rows):
    header, rows = real_rows
    keep = [i for i, h in enumerate(header) if h != "sensor_payload"]
    path = tmp_path / "in.csv"
    _write_csv(path, [[r[i] for i in keep] for r in rows], [header[i] for i in keep])
    with pytest.raises(pipeline.SchemaError, match="sensor_payload"):
        _run(tmp_path, stream=path)


def test_main_returns_nonzero_exit_code_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "nope.joblib")
    assert pipeline.main() == 2


def test_slow_consumer_blocks_producer_instead_of_dropping(tmp_path, monkeypatch):
    import time
    with open(config.STREAM_CSV, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [next(r) for _ in range(300)]
    path = tmp_path / "in.csv"
    _write_csv(path, rows, header)

    real_predict = pipeline._predict

    def slow(model, batch):
        time.sleep(0.01)
        return real_predict(model, batch)

    monkeypatch.setattr(pipeline, "_predict", slow)
    summary = _run(tmp_path, stream=path, queue_size=10, batch_size=5)
    assert summary["scored"] == 300 and summary["dead_lettered"] == 0  # nothing dropped
    assert summary["max_queue_depth"] <= 10 + 5  # memory stayed bounded
    assert summary["producer_blocked_s"] > 0
