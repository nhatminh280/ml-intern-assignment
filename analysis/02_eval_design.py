"""Step 4: evaluation harness + feature-group / model comparison (prototype, not the final features.py).

Evaluation: repeated StratifiedGroupKFold on account_id. Metrics reported overall AND on the
"normal accounts" subset (where the hard 63 positives live).      python analysis/02_eval_design.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
D = Path(__file__).resolve().parents[1] / "data"
SEEDS = [0, 1, 2, 3, 4]

tr = pd.read_csv(D / "sessions_train.csv")
tr["ts"] = pd.to_datetime(tr.event_ts, utc=True)
y = tr.label.values
groups = tr.account_id.values
rate = tr.groupby("account_id").label.transform("mean")
is_normal = (rate <= 0.5).values  # evaluation-only subgroup (uses labels, never a model input)

# ---------------------------------------------------------------- prototype features, by group
F = pd.DataFrame(index=tr.index)
F["sensor_consistency"] = tr.sensor_consistency
F["handshake_ms"] = np.log1p(tr.handshake_ms)
F["retry_count"] = tr.retry_count
for c in ["session_duration_s", "scan_duration_ms"]:
    F[c] = np.log1p(tr[c])
for c in ["visible_network_count", "battery_level", "storage_free_ratio", "ram_used_ratio", "process_count"]:
    F[c] = tr[c]
F["step_ratio"] = np.log1p(tr.step_ratio * 1000)

P = tr.sensor_payload.map(json.loads)
F["n_sensors"] = P.map(len)
F["n_perm"] = tr.granted_permissions.fillna("").map(lambda s: len([x for x in s.split(";") if x]))
F["mean_var"] = P.map(lambda d: np.mean([v["var"] for v in d.values()]))
F["min_var"] = P.map(lambda d: np.min([v["var"] for v in d.values()]))
SENSORS = ["gyro", "grav", "rot", "prox", "baro", "mag", "light", "accel"]
for s in SENSORS:
    F[f"has_{s}"] = P.map(lambda d, s=s: int(s in d))
hr = tr.ts.dt.hour + tr.ts.dt.minute / 60
F["hour_sin"], F["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
F["ua_major"] = tr.client_ua.str.extract(r"(?:GCApp/|GCApp v|gcapp-)(\d)")[0].astype(float)
for c in ["connection_type", "os_family", "app_build_channel"]:
    F = F.join(pd.get_dummies(tr[c], prefix=c, dtype=float))
for c in ["noise_a", "noise_b", "noise_c"]:
    F[c] = tr[c]

G = {
    "core2 (consistency+handshake)": ["sensor_consistency", "handshake_ms"],
    "+ retry_count": ["retry_count"],
    "+ other 8 numeric cols": ["session_duration_s", "scan_duration_ms", "visible_network_count", "battery_level",
                               "storage_free_ratio", "ram_used_ratio", "process_count", "step_ratio"],
    "+ n_sensors, n_perm": ["n_sensors", "n_perm"],
    "+ sensor variance (mean/min)": ["mean_var", "min_var"],
    "+ sensor presence flags": [f"has_{s}" for s in SENSORS],
    "+ hour (sin/cos)": ["hour_sin", "hour_cos"],
    "+ UA app version": ["ua_major"],
    "+ categoricals (one-hot)": [c for c in F if c.startswith(("connection_type_", "os_family_", "app_build_channel_"))],
    "+ noise_a/b/c": ["noise_a", "noise_b", "noise_c"],
}


# ---------------------------------------------------------------- evaluation
def make_lr(balanced=False):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced" if balanced else None))


def make_hgb():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.1, max_iter=200, random_state=0)


def metrics(p):
    yn, pn = y[is_normal], p[is_normal]
    top = pn >= np.quantile(pn, 0.98)
    return {"AP_all": average_precision_score(y, p), "AUC_all": roc_auc_score(y, p),
            "AUC_normal": roc_auc_score(yn, pn), "AP_normal": average_precision_score(yn, pn),
            "recall@2%_normal": yn[top].sum() / yn.sum()}


def evaluate(cols, model_fn):
    X = F[cols].values
    runs = []
    for seed in SEEDS:
        oof = np.zeros(len(y))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
            m = model_fn()
            m.fit(X[a], y[a])
            oof[b] = m.predict_proba(X[b])[:, 1]
        runs.append(metrics(oof))
    r = pd.DataFrame(runs)
    return r.mean(), r.std()


def table(rows):
    mean = pd.DataFrame({k: v[0] for k, v in rows.items()}).T
    sd = pd.DataFrame({k: v[1] for k, v in rows.items()}).T
    return pd.DataFrame({c: [f"{m:.3f}±{s:.3f}" for m, s in zip(mean[c], sd[c])] for c in mean},
                        index=mean.index).to_string()


if __name__ == "__main__":
    # sanity: does every CV fold contain a bad account? (otherwise a fold's metrics are meaningless)
    cnt = []
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(F, y, groups):
        cnt.append((int((~is_normal[b]).sum()), int(y[b].sum()), len(set(groups[b][~is_normal[b]]))))
    print("fold test sets (seed 0): [bad-account rows, positives, #bad accounts] =", cnt)
    print(f"normal-account positives: {y[is_normal].sum()} of {is_normal.sum()} rows; "
          f"naive baseline AP_normal ~ {y[is_normal].mean():.4f}")

    print("\n=== E0: single feature, LR (how much does each alone give?) ===")
    rows = {c: evaluate([c], make_lr) for c in ["sensor_consistency", "handshake_ms", "retry_count", "n_sensors",
                                                "n_perm", "mean_var", "step_ratio", "noise_a", "hour_cos", "ua_major"]}
    print(table(rows))

    print("\n=== E1: cumulative feature groups, LR ===")
    cols, rows = [], {}
    for name, add in G.items():
        cols = cols + add
        rows[name] = evaluate(cols, make_lr)
    print(table(rows))

    print("\n=== E1b: leave ONE group out of the full set, LR (what hurts when removed?) ===")
    allcols = [c for v in G.values() for c in v]
    rows = {"FULL": evaluate(allcols, make_lr)}
    for name, add in list(G.items())[1:]:
        rows["- " + name[2:]] = evaluate([c for c in allcols if c not in add], make_lr)
    print(table(rows))

    print("\n=== E2: model comparison on a fixed feature set ===")
    REC = [c for k in ["core2 (consistency+handshake)", "+ retry_count", "+ other 8 numeric cols",
                       "+ n_sensors, n_perm", "+ sensor variance (mean/min)", "+ sensor presence flags"] for c in G[k]]
    rows = {"LR": evaluate(REC, make_lr), "LR class_weight=balanced": evaluate(REC, lambda: make_lr(True)),
            "HistGradientBoosting": evaluate(REC, make_hgb)}
    print(table(rows))
