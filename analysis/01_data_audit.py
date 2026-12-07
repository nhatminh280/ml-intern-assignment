"""Step 2-3: data audit + EDA. Prints findings; no side effects.   python analysis/01_data_audit.py"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 200, "display.max_columns", 40)
D = Path(__file__).resolve().parents[1] / "data"


def h(t):
    print(f"\n{'=' * 8} {t} {'=' * 8}")


tr = pd.read_csv(D / "sessions_train.csv")
st = pd.read_csv(D / "stream_sessions.csv", dtype=str, keep_default_na=False)  # raw, nothing hidden
NUM = ["handshake_ms", "retry_count", "sensor_consistency", "session_duration_s", "scan_duration_ms",
       "visible_network_count", "battery_level", "storage_free_ratio", "ram_used_ratio",
       "process_count", "step_ratio", "noise_a", "noise_b", "noise_c"]
for c in NUM:  # coerce stream so we can compare; bad cells become NaN
    st[c] = pd.to_numeric(st[c].replace("", np.nan), errors="coerce")
tr["ts"] = pd.to_datetime(tr.event_ts, utc=True)
st["ts"] = pd.to_datetime(st.event_ts.replace("", np.nan), errors="coerce", utc=True)
y = tr.label

h("A1 shape / dtypes / duplicates")
print(tr.shape, st.shape)
print("dup session_id:", tr.session_id.duplicated().sum(), st.session_id.duplicated().sum(),
      "| fully duplicated train rows:", tr.drop(columns="session_id").duplicated().sum())

h("A2 numeric ranges (train)  [min p1 median p99 max]")
q = tr[NUM].quantile([0, .01, .5, .99, 1]).T
q["n_neg"] = (tr[NUM] < 0).sum()
print(q.round(3))
print("ratio cols outside [0,1]:", {c: int(((tr[c] < 0) | (tr[c] > 1)).sum())
                                    for c in ["sensor_consistency", "battery_level", "storage_free_ratio",
                                              "ram_used_ratio", "step_ratio"]})

h("A3 missing values  (train vs stream)")
print(pd.DataFrame({"train_%": tr[NUM].isna().mean() * 100, "stream_%": st[NUM].isna().mean() * 100}).round(1)
      .query("`train_%` > 0 or `stream_%` > 0"))

h("B1 target")
print(y.value_counts().to_dict(), f"rate={y.mean():.4f}")
g = tr.groupby("account_id").label.agg(["size", "sum", "mean"])
print("accounts:", len(g), "| with >=1 positive:", (g["sum"] > 0).sum(), "| rate>0.5:", (g["mean"] > .5).sum())
print(g.sort_values("mean", ascending=False).head(8).round(3))
bad = tr.account_id.isin(g.index[g["mean"] > .5])
print(f"bad accounts: {bad.sum()} rows, label rate {y[bad].mean():.3f} | other accounts: {(~bad).sum()} rows,"
      f" label rate {y[~bad].mean():.4f} ({y[~bad].sum()} positives)")

h("B2 single-feature AUC vs label  (0.5 = useless; shown as max(auc,1-auc))")
tr["n_sensors"] = tr.sensor_payload.map(lambda p: len(json.loads(p)))
tr["n_perm"] = tr.granted_permissions.fillna("").map(lambda s: len([x for x in s.split(";") if x]))
rows = {}
for c in NUM + ["n_sensors", "n_perm"]:
    def auc(mask):
        m = mask & tr[c].notna()
        if y[m].nunique() < 2:
            return np.nan
        a = roc_auc_score(y[m], tr.loc[m, c])
        return max(a, 1 - a)
    rows[c] = {"all": auc(y.notna()), "within_bad_accts": auc(bad), "within_other_accts": auc(~bad)}
print(pd.DataFrame(rows).T.round(3).sort_values("all", ascending=False))

h("B3 categorical: label rate")
for c in ["connection_type", "os_family", "app_build_channel"]:
    print(tr.groupby(c).label.agg(["size", "mean"]).round(3).T.to_string(), "\n")

h("B4 label rate by n_sensors / n_perm")
print(tr.groupby("n_sensors").label.agg(["size", "mean"]).round(3).T.to_string())
print(tr.groupby("n_perm").label.agg(["size", "mean"]).round(3).T.to_string())
print("n_sensors by account type:", tr.groupby(bad).n_sensors.mean().round(2).to_dict(),
      "| n_perm:", tr.groupby(bad).n_perm.mean().round(2).to_dict())

h("B5 sensor payload internals (train)")
recs = []
for p, lab in zip(tr.sensor_payload, y):
    for k, v in json.loads(p).items():
        recs.append((k, v["mean"], v["var"], v["n"], lab))
s = pd.DataFrame(recs, columns=["sensor", "mean", "var", "n", "label"])
print(s.groupby("sensor")[["mean", "var", "n"]].describe().loc[:, (slice(None), ["mean", "min", "max"])].round(2))
print("mean(var) by label:", s.groupby("label")["var"].mean().round(3).to_dict(),
      "| mean(n) by label:", s.groupby("label")["n"].mean().round(2).to_dict())

h("B6 timestamp")
print("hour_of_day vs event_ts hour: match =", round((tr.hour_of_day == tr.ts.dt.hour).mean(), 3))
off = ((tr.hour_of_day - tr.ts.dt.hour) % 24)
print("offset constant within an account? distinct offsets per account (median):",
      off.groupby(tr.account_id).nunique().median())
print("label rate by event_ts hour:", tr.groupby(tr.ts.dt.hour).label.mean().round(3).to_dict())
print("label rate by weekday:", tr.groupby(tr.ts.dt.day_of_week).label.mean().round(3).to_dict())

h("B7 client_ua")
def parse_ua(s):
    for pat in (r"^GCApp/(\d+)\.\d+\.\d+ \((os_[a-z]); build=(\w+)\)$",
                r"^(OS_[A-Z]) GCApp v(\d+)\.\d+\.\d+ \[(\w+)\]$",
                r"^gcapp-(\d+)\.\d+\.\d+-(\w+) (os_[a-z])$"):
        m = re.match(pat, s)
        if m:
            g_ = m.groups()
            if pat.startswith("^GCApp"): return g_[0], g_[1], g_[2]
            if pat.startswith("^(OS_"): return g_[1], g_[0].lower(), g_[2]
            return g_[0], g_[2], g_[1]
    return None
parsed = tr.client_ua.map(parse_ua)
print("unparsed UA in train:", parsed.isna().sum(), "| stream:", st.client_ua.map(parse_ua).isna().sum())
tr["ua_major"] = parsed.map(lambda t: t[0] if t else None)
tr["ua_os"] = parsed.map(lambda t: t[1] if t else None)
tr["ua_ch"] = parsed.map(lambda t: t[2].lower() if t else None)
print("UA os != os_family:", (tr.ua_os != tr.os_family).mean().round(4),
      "| UA channel != app_build_channel:", (tr.ua_ch != tr.app_build_channel).mean().round(4))
print("label by UA major version:", tr.groupby("ua_major").label.mean().round(3).to_dict())

h("B8 missingness vs label / account type")
for c in ["sensor_consistency", "battery_level"]:
    m = tr[c].isna()
    print(c, "label rate missing/present:", y[m].mean().round(3), y[~m].mean().round(3),
          "| missing rate bad/other accts:", m[bad].mean().round(3), m[~bad].mean().round(3))

h("B9 feature correlation (|r|>0.3, train)")
cm = tr[NUM[:11] + ["n_sensors", "n_perm"]].corr()
pairs = [(a, b, round(cm.loc[a, b], 2)) for i, a in enumerate(cm.index) for b in cm.columns[i + 1:] if abs(cm.loc[a, b]) > .3]
print(pairs)

h("C1 train vs stream drift (KS statistic; >0.1 would be notable)")
from scipy.stats import ks_2samp
st["n_sensors"] = st.sensor_payload.map(lambda p: len(json.loads(p)) if p.startswith("{") and p.endswith("}") else np.nan)
st["n_perm"] = st.granted_permissions.map(lambda s: len([x for x in s.split(";") if x]))
ks = {c: ks_2samp(tr[c].dropna(), st[c].dropna()).statistic for c in NUM[:11] + ["n_sensors", "n_perm"]}
print(pd.Series(ks).round(3).sort_values(ascending=False).to_dict())
for c in ["connection_type", "os_family", "app_build_channel"]:
    print(c, "train/stream %:", (tr[c].value_counts(normalize=True).round(3).to_dict()),
          (st[c].value_counts(normalize=True).round(3).to_dict()))

h("C2 stream: account structure and 'bad-looking' accounts")
# no labels here; use the strongest signals (handshake_ms, sensor_consistency) as a proxy for account type
sa = st.groupby("account_id").agg(n=("session_id", "size"), hs=("handshake_ms", "mean"),
                                 sc=("sensor_consistency", "mean"))
ta = tr.groupby("account_id").agg(hs=("handshake_ms", "mean"), sc=("sensor_consistency", "mean"))
ta["bad"] = g["mean"] > .5
print("train bad accts   hs/sc mean:", ta[ta.bad][["hs", "sc"]].mean().round(2).to_dict())
print("train other accts hs/sc mean:", ta[~ta.bad][["hs", "sc"]].mean().round(2).to_dict())
print("stream accounts that look 'bad' (hs>150 & sc<0.4):", int(((sa.hs > 150) & (sa.sc < .4)).sum()), "of", len(sa))
print(sa.sort_values("hs", ascending=False).head(5).round(2))
