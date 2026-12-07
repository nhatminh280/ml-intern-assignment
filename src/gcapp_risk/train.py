"""Train the model and write the artifact: `python -m gcapp_risk.train` (or `make train`).

Evaluation (why, in README): repeated StratifiedGroupKFold on account_id. The stream holds unseen
accounts and positives are concentrated in 6 of 140 accounts, so a random split would leak account
identity. We report overall metrics AND metrics on the "normal accounts" subset, because the overall
numbers mostly reflect telling bad accounts from normal ones. No hyperparameter tuning on purpose.

v2: the model is a routed pair of logistic regressions (scoring.py) fed with account-relative features
(account_state.py). Training replays the train set in event_ts order through the SAME AccountState code
the pipeline uses. The v1 model (one LR on 7 plain features) is re-evaluated in every CV run as the baseline.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from . import config, features, scoring

SEEDS = [0, 1, 2, 3, 4]
ALERT_FRACTION = 0.02  # "recall@2%" reporting convention


def load_train() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Rows in EVENT-TIME order (the file is shuffled), as strings like the stream reader produces."""
    df = pd.read_csv(config.TRAIN_CSV, dtype=str, keep_default_na=False)
    ts = pd.to_datetime(df["event_ts"], utc=True, format="ISO8601")  # train timestamps are all valid
    df = df.loc[ts.sort_values(kind="stable").index].reset_index(drop=True)
    y = df.pop("label").astype(int).to_numpy()
    return df, y, df["account_id"].to_numpy()


def featurize_train(df: pd.DataFrame) -> pd.DataFrame:
    """One replay through a fresh AccountState: the same code path the pipeline runs on the stream."""
    return features.featurize(df, features.new_state())


def account_is_bad(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Train-time rule: an account is 'bad' when most of its sessions are positive (6 of 140 here)."""
    return pd.Series(y).groupby(groups).transform("mean").to_numpy() > 0.5


def prec_at_recall(y: np.ndarray, p: np.ndarray, recall: float = 0.3) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    return float(prec[rec >= recall].max())


def metrics(y: np.ndarray, p: np.ndarray, normal: np.ndarray) -> dict:
    yn, pn = y[normal], p[normal]
    top = pn >= np.quantile(pn, 1 - ALERT_FRACTION)
    return {"AP_all": average_precision_score(y, p), "AUC_all": roc_auc_score(y, p),
            "AUC_normal": roc_auc_score(yn, pn), "AP_normal": average_precision_score(yn, pn),
            "prec@recall30_normal": prec_at_recall(yn, pn),
            "recall@2%_normal": float(yn[top].sum() / yn.sum())}


def cross_validate(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, fit_kwargs: dict | None = None):
    """Repeated grouped CV of the routed model, plus the v1 baseline (pooled LR on the 7 plain features).

    Account-relative features are causal and label-free, so computing them once on the whole train
    set does not leak labels across folds. 'Which accounts are bad' IS a label rule, so it is
    recomputed from the training fold only.
    """
    normal = ~account_is_bad(y, groups)  # evaluation-only subgroup
    runs, base_runs, oofs = [], [], []
    for seed in SEEDS:
        route = np.empty(len(y), dtype=object)
        score, base = np.zeros(len(y)), np.zeros(len(y))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
            bad_a = account_is_bad(y[a], groups[a])
            m = scoring.fit(X.iloc[a], y[a], bad_a, **(fit_kwargs or {}))
            route[b], score[b] = m.predict(X.iloc[b])
            base[b] = scoring._lr().fit(X.iloc[a][features.MODEL_FEATURES], y[a]).predict_proba(
                X.iloc[b][features.MODEL_FEATURES])[:, 1]
        runs.append(metrics(y, score, normal))
        base_runs.append(metrics(y, base, normal))
        oofs.append((route, score))
    return pd.DataFrame(runs), pd.DataFrame(base_runs), oofs


def pick_threshold(y: np.ndarray, score: np.ndarray) -> dict:
    """F1-optimal cutoff on out-of-fold scores. Frozen at train time, never derived from the stream."""
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return {"value": float(thr[i]), "rule": "max F1 on out-of-fold scores of this model's routes",
            "oof_precision": float(prec[i]), "oof_recall": float(rec[i])}


def route_thresholds(y: np.ndarray, oofs: list) -> tuple[dict, dict]:
    """One alert threshold per model (their probabilities are on different scales), chosen on the
    out-of-fold (route, score) pairs of all seeds stacked. Also returns per-route precision/recall
    at those thresholds, so nobody has to guess what 'alert' means on each route."""
    route = np.concatenate([r for r, _ in oofs])
    score = np.concatenate([s for _, s in oofs])
    yy = np.tile(y, len(oofs))
    thresholds = {
        "normal": pick_threshold(yy[route == "normal"], score[route == "normal"]),
        "pooled": pick_threshold(yy[route != "normal"], score[route != "normal"]),
    }
    per_route = {}
    for name in scoring.ROUTES:
        m = route == name
        t = thresholds["normal" if name == "normal" else "pooled"]["value"]
        flag = score[m] >= t
        tp = int((flag & (yy[m] == 1)).sum())
        per_route[name] = {"share_of_sessions": float(m.mean()), "positive_rate": float(yy[m].mean()),
                           "alert_rate": float(flag.mean()), "precision": tp / max(int(flag.sum()), 1),
                           "recall": tp / max(int(yy[m].sum()), 1)}
    return thresholds, per_route


def main() -> None:
    df, y, groups = load_train()
    X = featurize_train(df)
    routed, v1, oofs = cross_validate(X, y, groups)
    thresholds, per_route = route_thresholds(y, oofs)

    model = scoring.fit(X, y, account_is_bad(y, groups))
    coefs = {name: dict(zip(cols, est[-1].coef_[0].round(3).tolist()))
             for name, est, cols in [("pooled", model.pooled, model.pooled_cols), ("normal", model.normal, model.normal_cols)]}
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "python_version": platform.python_version(),
        "features": features.ALL_FEATURES, "state_fields": features.STATE_FIELDS,
        "min_history": features.MIN_HISTORY, "n_train": int(len(y)), "positive_rate": float(y.mean()),
        "standardized_coefficients": coefs,
        "cv": {"scheme": f"StratifiedGroupKFold(5) by account_id, seeds={SEEDS}; metrics on normal accounts "
                         "unless suffixed _all", "routed_mean": routed.mean().to_dict(),
               "routed_std_over_seeds": routed.std().to_dict(), "v1_baseline_mean": v1.mean().to_dict(),
               "v1_baseline_std_over_seeds": v1.std().to_dict()},
        "thresholds": thresholds, "per_route_at_threshold": per_route,
    }
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, config.MODEL_PATH)
    config.MODEL_PATH.with_name("model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"CV mean over {len(SEEDS)} seeds (routed | v1 baseline):")
    for k in routed.columns:
        print(f"  {k:<22} {routed[k].mean():.3f} +/-{routed[k].std():.3f} | {v1[k].mean():.3f} +/-{v1[k].std():.3f}")
    for k, t in thresholds.items():
        print(f"threshold[{k}]={t['value']:.4f} (OOF precision {t['oof_precision']:.2f}, recall {t['oof_recall']:.2f})")
    for k, r in per_route.items():
        print(f"  route {k:<12} " + ", ".join(f"{a}={b:.3f}" for a, b in r.items()))
    print(f"saved {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
