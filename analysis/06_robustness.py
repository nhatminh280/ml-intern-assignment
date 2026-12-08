"""Robustness of v2 (routed model + account baselines) vs v1 (one LR, 7 plain features), on splits that
were NOT used to choose v2.   PYTHONPATH=src python analysis/06_robustness.py

A. Time split: fit on the earliest X% of sessions, test on the rest. Thresholds are chosen from grouped
   CV inside the early part only, then applied to the late part (does the frozen threshold transfer?).
B. Leave-one-bad-account-out: 6 folds, each holding out exactly ONE of the 6 bad accounts (plus ~1/6 of the
   normal accounts). Asks: does the model catch a bad account it never saw?
Metrics are on normal accounts unless stated. Evaluation-only labels: which accounts are bad.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from gcapp_risk import features, scoring, train

warnings.filterwarnings("ignore")
df, y, g = train.load_train()  # event-time order
X = train.featurize_train(df)
bad_all = train.account_is_bad(y, g)
V1 = features.MODEL_FEATURES


def v1_fit_predict(Xa, ya, Xb):
    return scoring._lr().fit(Xa[V1], ya).predict_proba(Xb[V1])[:, 1]


def ranking(yt, p):
    top = p >= np.quantile(p, 0.98)
    return {"AP": average_precision_score(yt, p), "prec@r30": train.prec_at_recall(yt, p),
            "recall@2%": yt[top].sum() / yt.sum(), "n_pos": int(yt.sum())}


# ---------------------------------------------------------------- A. time split
print("== A. time split (late part, normal accounts only)")
rows = []
for cut in (0.5, 0.6, 0.7):
    k = int(len(y) * cut)
    e, l = np.arange(k), np.arange(k, len(y))
    Xe, ye, ge = X.iloc[e], y[e], g[e]
    m = scoring.fit(Xe, ye, train.account_is_bad(ye, ge))
    route, score = m.predict(X.iloc[l])
    v1p = v1_fit_predict(Xe, ye, X.iloc[l])
    nl = ~bad_all[l]
    r2, v1r = ranking(y[l][nl], score[nl]), ranking(y[l][nl], v1p[nl])
    # frozen thresholds from grouped CV inside the early part
    _, _, oofs = train.cross_validate(Xe.reset_index(drop=True), ye, ge)
    thr, _ = train.route_thresholds(ye, oofs)
    t = np.where(route == "normal", thr["normal"]["value"], thr["pooled"]["value"])
    flag = (score >= t)[nl]
    tp = int((flag & (y[l][nl] == 1)).sum())
    rows.append({"cut": cut, "late_rows": len(l), "pos_late_normal": r2["n_pos"],
                 "v1 AP": v1r["AP"], "v2 AP": r2["AP"], "v1 prec@r30": v1r["prec@r30"], "v2 prec@r30": r2["prec@r30"],
                 "v1 rec@2%": v1r["recall@2%"], "v2 rec@2%": r2["recall@2%"],
                 "v2 thr precision": tp / max(flag.sum(), 1), "v2 thr recall": tp / max(r2["n_pos"], 1)})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---------------------------------------------------------------- B. leave-one-bad-account-out
print("\n== B. leave-one-bad-account-out (6 folds, one bad account each; normal accounts spread over folds)")
bad_accts = sorted(set(g[bad_all]))
norm_accts = np.array(sorted(set(g[~bad_all])))
thr_full = train.route_thresholds(y, train.cross_validate(X, y, g)[2])[0]
per_acct, norm_runs = [], []
for seed in range(5):
    rng = np.random.default_rng(seed)
    fold_of = {a: i for i, a in enumerate(bad_accts)}
    fold_of.update(dict(zip(norm_accts, rng.permutation(len(norm_accts)) % len(bad_accts))))
    fold = np.array([fold_of[a] for a in g])
    route, score, v1s = np.empty(len(y), object), np.zeros(len(y)), np.zeros(len(y))
    for f in range(len(bad_accts)):
        a, b = np.where(fold != f)[0], np.where(fold == f)[0]
        m = scoring.fit(X.iloc[a], y[a], train.account_is_bad(y[a], g[a]))
        route[b], score[b] = m.predict(X.iloc[b])
        v1s[b] = v1_fit_predict(X.iloc[a], y[a], X.iloc[b])
    # v1 threshold: max-F1 on its own OOF scores, as in the shipped v1
    t1 = train.pick_threshold(y, v1s)["value"]
    flag2 = score >= np.where(route == "normal", thr_full["normal"]["value"], thr_full["pooled"]["value"])
    for acct in bad_accts:
        m = g == acct
        pos = m & (y == 1)
        per_acct.append({"seed": seed, "account": acct, "positives": int(pos.sum()),
                         "v1 recall": (v1s[pos] >= t1).mean(), "v2 recall": flag2[pos].mean(),
                         "v2 routed bad_profile": (route[m] == "bad_profile").mean(),
                         "v2 routed normal": (route[m] == "normal").mean(),
                         "v2 routed cold_start": (route[m] == "cold_start").mean()})
    nm = ~bad_all
    norm_runs.append({"v1": ranking(y[nm], v1s[nm]), "v2": ranking(y[nm], score[nm])})
pa = pd.DataFrame(per_acct).groupby("account").mean(numeric_only=True).drop(columns="seed")
print("held-out bad account: share of its positives caught at the frozen thresholds (mean over 5 normal-fold seeds)")
print(pa.round(2).to_string())
print("\nnormal accounts under this partition (mean over 5 seeds):")
print(pd.DataFrame({k: pd.DataFrame([r[k] for r in norm_runs]).mean() for k in ("v1", "v2")}).round(3).to_string())
print("\n(caveat: thresholds were chosen using all accounts, so B's recall is mildly optimistic.)")
