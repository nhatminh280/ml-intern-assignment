"""Train/serve skew: the same rows must yield identical features whether they come from pandas
(floats, training-style) or from csv.DictReader (strings, streaming-style)."""
import csv

import numpy as np
import pandas as pd

from gcapp_risk import config, features

N = 300


def _rows_as_dicts():
    with open(config.STREAM_CSV, newline="") as f:
        return [r for _, r in zip(range(N), csv.DictReader(f))]


def test_string_path_equals_float_path():
    rows = _rows_as_dicts()
    from_strings = pd.DataFrame(rows)  # what the pipeline sees (all str)
    ids = {r["session_id"] for r in rows}
    full = pd.read_csv(config.STREAM_CSV)  # pandas-typed, with float/NaN conversions
    from_floats = full[full.session_id.isin(ids)].reset_index(drop=True)
    assert list(from_floats.session_id) == [r["session_id"] for r in rows]

    a = features.model_matrix(from_strings)
    b = features.model_matrix(from_floats)
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=0, equal_nan=True)


def test_build_features_has_stable_columns_even_if_everything_is_bad():
    bad = pd.DataFrame([{c: "garbage" for c in features.NUMERIC_COLS} |
                        {"event_ts": "", "sensor_payload": '{"gy', "granted_permissions": None, "client_ua": "??"}])
    out = features.build_features(bad)
    assert set(features.MODEL_FEATURES) <= set(out.columns)
    assert out[["n_sensors", "mean_var", "sensor_consistency"]].isna().all().all()
    assert out.loc[0, "n_perm"] == 0  # no permissions is a valid value, not an error


def test_record_issues_flags_the_known_stream_defects():
    good = {c: "1" for c in features.NUMERIC_COLS} | {
        "event_ts": "2026-10-04T05:24:22.173758Z", "sensor_payload": '{"gyro":{"mean":1,"var":2,"n":3}}',
        "granted_permissions": "sms", "client_ua": "gcapp-5.9.5-STABLE os_a", "account_id": "acct_1"}
    assert features.record_issues(good) == []
    assert features.record_issues({**good, "account_id": "  "}) == ["account_id"]
    assert features.record_issues({**good, "event_ts": ""}) == ["event_ts"]
    assert features.record_issues({**good, "sensor_payload": '{"gyro":{"mean":1,"v'}) == ["sensor_payload"]
    assert features.record_issues({**good, "handshake_ms": "N/A"}) == ["handshake_ms"]
    assert features.record_issues({**good, "retry_count": "-"}) == ["retry_count"]
    # legitimately-empty optional readings are not defects
    assert features.record_issues({**good, "sensor_consistency": "", "battery_level": ""}) == []


def test_stream_file_has_exactly_the_documented_defects():
    with open(config.STREAM_CSV, newline="") as f:
        flagged = {r["session_id"]: features.record_issues(r) for r in csv.DictReader(f)}
    flagged = {k: v for k, v in flagged.items() if v}
    assert len(flagged) == 8, flagged
