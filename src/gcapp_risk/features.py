"""Feature engineering - the SINGLE place used by both training and serving.

The model artifact is one sklearn Pipeline whose first step is `model_matrix` (module-level so
joblib can pickle it by import path), so serving just calls `model.predict_proba(raw_df)`.

All parsers take ONE raw value and raise ValueError when it is unusable; `build_features` turns
those errors into NaN so a bad field degrades a single feature instead of the whole record. What to
do about a bad record (dead-letter vs score-with-imputation) is the pipeline's policy, see
`record_issues`.

Raw columns may arrive as floats (pandas) or strings (csv.DictReader). Everything numeric goes
through pd.to_numeric, so both paths produce identical features (tests/test_skew.py).
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Mapping

import numpy as np
import pandas as pd

from .account_state import AccountState

NUMERIC_COLS = [
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level", "storage_free_ratio",
    "ram_used_ratio", "process_count", "step_ratio",
]

# Columns fed to the model (frozen after analysis/02_eval_design.py + ablation):
#  * kept: the strongest session-level signals, incl. sensor-variance stats parsed from the payload.
#  * parsed but NOT used: hour/day_of_week (event_ts) and UA version - they are account proxies
#    (bad accounts are more active at night / on app v6); inside normal accounts their single-feature
#    AUC is 0.455 / 0.424, i.e. below chance. noise_a/b/c, categoricals, step_ratio add nothing.
MODEL_FEATURES = [
    "sensor_consistency", "log_handshake_ms", "retry_count",
    "n_sensors", "n_perm", "mean_var", "min_var",
]

# Account-relative features (v2): x minus the mean of the account's PREVIOUS sessions. A session is
# suspicious when it deviates from its own account's habit, and each account has its own level.
# Handshake is relative on the raw value and profiled on its log, as in analysis/04_account_baseline.py.
MIN_HISTORY = 5  # prior observations needed before an account has a baseline
REL_BASES = ["sensor_consistency", "handshake_ms", "retry_count", "mean_var", "n_perm", "n_sensors"]
REL_FEATURES = [f"{c}__rel" for c in REL_BASES]
# Label-free account profile read by the router: running means of consistency and log handshake.
PROFILE_FEATURES = ["acc_sensor_consistency", "acc_log_handshake_ms"]
STATE_FIELDS = sorted({*REL_BASES, "log_handshake_ms"})
ALL_FEATURES = MODEL_FEATURES + REL_FEATURES + PROFILE_FEATURES

# Raw fields the model actually consumes. A malformed value in one of these means the score was
# computed from an imputed feature => the pipeline marks the record `degraded`. Malformed fields
# outside this list (event_ts, client_ua, unused numerics) are still reported in `issues` only.
MODEL_INPUT_FIELDS = [
    "handshake_ms", "retry_count", "sensor_consistency", "sensor_payload", "granted_permissions",
    "account_id",
]

TS_COLS = ["hour", "day_of_week", "hour_sin", "hour_cos"]
PAYLOAD_COLS = ["n_sensors", "mean_var", "min_var"]
PERM_COLS = ["n_perm"]
UA_COLS = ["ua_version", "ua_major", "ua_os", "ua_channel"]

_UA_PATTERNS = [  # the three client_ua formats seen in the data
    re.compile(r"^GCApp/(?P<v>\d+\.\d+\.\d+) \((?P<os>os_[a-z]); build=(?P<ch>\w+)\)$", re.I),
    re.compile(r"^(?P<os>OS_[A-Z]) GCApp v(?P<v>\d+\.\d+\.\d+) \[(?P<ch>\w+)\]$", re.I),
    re.compile(r"^gcapp-(?P<v>\d+\.\d+\.\d+)-(?P<ch>\w+) (?P<os>os_[a-z])$", re.I),
]


def _is_blank(raw: object) -> bool:
    return raw is None or (isinstance(raw, float) and math.isnan(raw)) or (isinstance(raw, str) and not raw.strip())


def parse_timestamp(raw: object) -> dict:
    """event_ts (ISO 8601, UTC) -> hour, day_of_week and cyclic hour encoding."""
    if _is_blank(raw) or not isinstance(raw, str):
        raise ValueError(f"missing or non-string timestamp: {raw!r}")
    try:
        ts = datetime.fromisoformat(raw.strip())
    except ValueError as e:
        raise ValueError(f"bad timestamp: {raw!r}") from e
    ts = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
    frac = ts.hour + ts.minute / 60
    return {"hour": ts.hour, "day_of_week": ts.weekday(),
            "hour_sin": math.sin(2 * math.pi * frac / 24), "hour_cos": math.cos(2 * math.pi * frac / 24)}


def parse_sensor_payload(raw: object) -> dict:
    """JSON string -> n_sensors plus mean/min of the per-sensor variance.

    Fewer sensors and lower variance both indicate risk (analysis/02_eval_design.py).
    """
    if not isinstance(raw, str):
        raise ValueError(f"payload is not a string: {raw!r}")
    data = json.loads(raw)  # JSONDecodeError is a ValueError
    if not isinstance(data, dict):
        raise ValueError("payload is not a JSON object")
    try:
        variances = [float(v["var"]) for v in data.values()]
    except (TypeError, KeyError, ValueError) as e:
        raise ValueError("payload sensor entry without a numeric 'var'") from e
    return {"n_sensors": len(data),
            "mean_var": float(np.mean(variances)) if variances else math.nan,
            "min_var": float(np.min(variances)) if variances else math.nan}


def parse_permissions(raw: object) -> dict:
    """'a;b;c' -> n_perm. Empty/missing means no permissions granted."""
    if _is_blank(raw):
        return {"n_perm": 0}
    if not isinstance(raw, str):
        raise ValueError(f"permissions is not a string: {raw!r}")
    return {"n_perm": len([p for p in raw.split(";") if p.strip()])}


def parse_client_ua(raw: object) -> dict:
    """Normalise the 3 client_ua formats into version / major / os / channel."""
    if isinstance(raw, str):
        for pat in _UA_PATTERNS:
            m = pat.match(raw.strip())
            if m:
                return {"ua_version": m["v"], "ua_major": float(m["v"].split(".")[0]),
                        "ua_os": m["os"].lower(), "ua_channel": m["ch"].lower()}
    raise ValueError(f"unrecognised client_ua: {raw!r}")


def _expand(series: pd.Series, fn, cols: list[str]) -> pd.DataFrame:
    rows = []
    for v in series:
        try:
            rows.append(fn(v))
        except ValueError:
            rows.append({})
    return pd.DataFrame(rows, index=series.index).reindex(columns=cols)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw DataFrame (train or stream schema; floats or strings) -> all engineered features."""
    out = pd.DataFrame(index=df.index)
    for c in NUMERIC_COLS:
        out[c] = pd.to_numeric(df[c], errors="coerce")  # "N/A", "-", "" -> NaN
    out["log_handshake_ms"] = np.log1p(out["handshake_ms"])
    for col_src, fn, cols in [("event_ts", parse_timestamp, TS_COLS),
                              ("sensor_payload", parse_sensor_payload, PAYLOAD_COLS),
                              ("granted_permissions", parse_permissions, PERM_COLS),
                              ("client_ua", parse_client_ua, UA_COLS)]:
        parsed = _expand(df[col_src], fn, cols)
        for c in cols:
            out[c] = parsed[c] if c in ("ua_version", "ua_os", "ua_channel") else pd.to_numeric(parsed[c])
    return out


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """First step of the model Pipeline: raw frame -> the frozen MODEL_FEATURES."""
    return build_features(df)[MODEL_FEATURES]


def new_state() -> AccountState:
    return AccountState(STATE_FIELDS, MIN_HISTORY)


def featurize(df: pd.DataFrame, state: AccountState) -> pd.DataFrame:
    """Raw rows IN ARRIVAL ORDER -> ALL_FEATURES. Advances `state`, so call it once per row.

    Relative features are 0 ("no deviation") when the account has no baseline yet or the field is
    missing; profile features are NaN then, which the router treats as cold start.
    """
    base = build_features(df)
    ids = df["account_id"] if "account_id" in df else [None] * len(df)
    past = state.observe(ids, base)
    out = base[MODEL_FEATURES].copy()
    for c in REL_BASES:
        out[f"{c}__rel"] = (base[c] - past[c]).fillna(0.0)
    out["acc_sensor_consistency"] = past["sensor_consistency"]
    out["acc_log_handshake_ms"] = past["log_handshake_ms"]
    return out[ALL_FEATURES]


def record_issues(row: Mapping) -> list[str]:
    """Names of fields in ONE raw record that are present but unusable.

    Genuinely empty numeric cells are NOT issues: sensor_consistency/battery_level are legitimately
    missing ~4-7% of the time in clean data. The pipeline owns the policy for what to do about issues.
    """
    issues = []
    for name, fn in [("event_ts", parse_timestamp), ("sensor_payload", parse_sensor_payload),
                     ("granted_permissions", parse_permissions), ("client_ua", parse_client_ua)]:
        try:
            fn(row.get(name))
        except ValueError:
            issues.append(name)
    acct = row.get("account_id")
    if not isinstance(acct, str) or not acct.strip():
        issues.append("account_id")  # scored, but without an account baseline
    for c in NUMERIC_COLS:
        v = row.get(c)
        if not _is_blank(v) and pd.isna(pd.to_numeric(v, errors="coerce")):
            issues.append(c)
    return issues
