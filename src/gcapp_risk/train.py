"""Train the model and write the artifact: `python -m gcapp_risk.train` (or `make train`).

Evaluation (why, in README): repeated StratifiedGroupKFold on account_id. The stream holds unseen
accounts and positives are concentrated in 6 of 140 accounts, so a random split would leak account
identity. We report overall metrics AND metrics on the "normal accounts" subset, because the overall
numbers mostly reflect telling bad accounts from normal ones. No hyperparameter tuning on purpose.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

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


def pick_threshold(y: np.ndarray, oof: np.ndarray) -> dict:
    """F1-optimal cutoff on out-of-fold scores. Frozen at train time, never derived from the stream."""
    prec, rec, thr = precision_recall_curve(y, oof)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return {"value": float(thr[i]), "rule": "max F1 on out-of-fold scores", "oof_precision": float(prec[i]),
            "oof_recall": float(rec[i]), "oof_alert_rate": float((oof >= thr[i]).mean())}


def main() -> None:
    df, y, groups = load_train()
    cv_mean, cv_std, oof = cross_validate(df, y, groups)
    threshold = pick_threshold(y, oof)

    model = make_model().fit(df, y)
    coefs = dict(zip(features.MODEL_FEATURES, model.named_steps["clf"].coef_[0].round(4).tolist()))
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "python_version": platform.python_version(),
        "features": features.MODEL_FEATURES, "standardized_coefficients": coefs,
        "n_train": int(len(y)), "positive_rate": float(y.mean()),
        "cv": {"scheme": f"StratifiedGroupKFold(5) by account_id, seeds={SEEDS}",
               "mean": cv_mean, "std_over_seeds": cv_std},
        "threshold": threshold,
    }
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, config.MODEL_PATH)
    config.MODEL_PATH.with_name("model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"CV (mean over {len(SEEDS)} seeds): " + ", ".join(f"{k}={v:.3f}" for k, v in cv_mean.items()))
    print(f"threshold={threshold['value']:.4f} (OOF precision {threshold['oof_precision']:.2f}, "
          f"recall {threshold['oof_recall']:.2f}, alert rate {threshold['oof_alert_rate']:.3f})")
    print(f"coefficients: {coefs}")
    print(f"saved {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
