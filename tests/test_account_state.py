"""AccountState must equal the pandas definition, whatever the batching, and must never see itself."""
import numpy as np
import pandas as pd

from gcapp_risk import features, train
from gcapp_risk.account_state import AccountState


def _reference_past_mean(df, col, min_history):
    return df.groupby("acct")[col].transform(lambda x: x.shift(1).expanding(min_periods=min_history).mean())


def test_matches_pandas_expanding_including_nans():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"acct": rng.choice(["a", "b", "c"], 400), "x": rng.normal(size=400)})
    df.loc[rng.random(400) < 0.15, "x"] = np.nan
    got = AccountState(["x"], 5).observe(df["acct"], df)
    np.testing.assert_allclose(got["x"], _reference_past_mean(df, "x", 5), rtol=1e-9, equal_nan=True)


def test_row_never_sees_itself_and_cold_start_is_nan():
    df = pd.DataFrame({"x": [10.0] * 5 + [99.0]})
    got = AccountState(["x"], 5).observe(["a"] * 6, df)["x"]
    assert got.iloc[:5].isna().all() and got.iloc[5] == 10.0  # baseline of 5 priors, excluding the 99 itself


def test_blank_account_gets_no_baseline_and_writes_nothing():
    st = AccountState(["x"], 1)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    got = st.observe([None, " ", "a"], df)
    assert got["x"].isna().all() and len(st) == 1


def test_production_features_equal_pandas_on_train_and_are_batch_invariant():
    df, y, g = train.load_train()  # event-time order
    one_shot = train.featurize_train(df)

    # incremental: random-sized batches through ONE state, as the pipeline does
    rng, st, parts, i = np.random.default_rng(1), features.new_state(), [], 0
    while i < len(df):
        n = int(rng.integers(1, 200))
        parts.append(features.featurize(df.iloc[i:i + n], st))
        i += n
    pd.testing.assert_frame_equal(pd.concat(parts), one_shot, check_exact=False, rtol=1e-9)

    # independent pandas definition of two of the features
    base = features.build_features(df)
    base["acct"] = df["account_id"].to_numpy()
    for col, out in [("sensor_consistency", "acc_sensor_consistency"), ("log_handshake_ms", "acc_log_handshake_ms")]:
        ref = _reference_past_mean(base, col, features.MIN_HISTORY)
        np.testing.assert_allclose(one_shot[out], ref, rtol=1e-9, equal_nan=True)
    ref_rel = (base["handshake_ms"] - _reference_past_mean(base, "handshake_ms", features.MIN_HISTORY)).fillna(0.0)
    np.testing.assert_allclose(one_shot["handshake_ms__rel"], ref_rel, rtol=1e-9, atol=1e-9)


def test_featurize_without_account_id_column_is_cold_start():
    row = {c: "1" for c in features.NUMERIC_COLS} | {"event_ts": "", "sensor_payload": "{}", "client_ua": "?",
                                                      "granted_permissions": ""}
    out = features.featurize(pd.DataFrame([row]), features.new_state())
    assert out[features.PROFILE_FEATURES].isna().all(axis=None) and (out[features.REL_FEATURES] == 0).all(axis=None)


def test_nan_field_does_not_consume_history():
    def past(xs):
        return AccountState(["x"], 5).observe(["a"] * len(xs), pd.DataFrame({"x": xs}))["x"]

    no_nan = past([1.0] * 6 + [7.0])
    assert no_nan.iloc[4] != no_nan.iloc[4] and no_nan.iloc[5] == 1.0   # 5 priors before row 5
    with_nan = past([np.nan] + [1.0] * 5 + [7.0])
    assert np.isnan(with_nan.iloc[5]) and with_nan.iloc[6] == 1.0       # NaN first: only 4 valid priors at row 5
