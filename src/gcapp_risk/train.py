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

from . import config, features

SEEDS = [0, 1, 2, 3, 4]
ALERT_FRACTION = 0.02  # "recall@2%" reporting convention


def load_train() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    # Read as strings so training goes through the exact same coercion path as the stream reader.
    df = pd.read_csv(config.TRAIN_CSV, dtype=str, keep_default_na=False)
    y = df.pop("label").astype(int).to_numpy()
    return df, y, df["account_id"].to_numpy()


def make_model() -> Pipeline:
    return Pipeline([
        ("features", FunctionTransformer(features.model_matrix)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def metrics(y: np.ndarray, p: np.ndarray, normal: np.ndarray) -> dict:
    yn, pn = y[normal], p[normal]
    top = pn >= np.quantile(pn, 1 - ALERT_FRACTION)
    return {"AP_all": average_precision_score(y, p), "AUC_all": roc_auc_score(y, p),
            "AUC_normal": roc_auc_score(yn, pn), "AP_normal": average_precision_score(yn, pn),
            "recall@2%_normal": float(yn[top].sum() / yn.sum())}


def cross_validate(df: pd.DataFrame, y: np.ndarray, groups: np.ndarray):
    acct_rate = pd.Series(y).groupby(groups).transform("mean").to_numpy()
    normal = acct_rate <= 0.5  # evaluation-only subgroup; labels are never a model input
    runs, oofs = [], []
    for seed in SEEDS:
        oof = np.zeros(len(y))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, groups):
            m = make_model().fit(df.iloc[a], y[a])
            oof[b] = m.predict_proba(df.iloc[b])[:, 1]
        runs.append(metrics(y, oof, normal))
        oofs.append(oof)
    r = pd.DataFrame(runs)
    return r.mean().to_dict(), r.std().to_dict(), np.mean(oofs, axis=0)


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
