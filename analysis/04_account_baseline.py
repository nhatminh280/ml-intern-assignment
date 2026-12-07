"""Research: why is precision low on normal accounts, and can account baselines + routing fix it?

    python analysis/04_account_baseline.py        (~1.5 min)

Sections
  A. prevalence ceiling   - precision at fixed recall as a function of AUC (pure arithmetic)
  B. pooled vs normal-only training, with/without account-relative features   (normal accounts)
  C. routed two-model design evaluated WITHOUT labels at serve time, per seed
  D. what the router does on the unlabelled stream

Caveats: only 63 positives live in normal accounts, and the account-relative feature family was
chosen after exploring those same positives. Seeds only change fold assignment, not the data, so
per-seed agreement is not independent evidence. Treat the gains as a range, not a point estimate.
"""
import contextlib
import importlib.util
import io
import warnings
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e", HERE / "02_eval_design.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)  # reuses the prototype features F, labels y, groups, is_normal, make_lr, make_hgb
F, tr, y, groups, normal = e.F, e.tr, e.y, e.groups, e.is_normal
order = tr.sort_values("ts").index


# ---------------------------------------------------------------- A. prevalence ceiling
def prec_at(auc, rec, prev):
    d = 2 ** 0.5 * NormalDist().inv_cdf(auc)  # equal-variance binormal: AUC = Phi(d / sqrt 2)
    fpr = 1 - NormalDist().cdf(d + NormalDist().inv_cdf(1 - rec))
    return rec * prev / (rec * prev + fpr * (1 - prev))


prev = y[normal].mean()
print(f"== A. precision ceiling in normal accounts (prevalence {prev:.4f})")
for auc in (0.90, 0.93, 0.95, 0.97):
    print(f"   AUC {auc:.2f}: precision at recall 0.3 = {prec_at(auc, .3, prev):.2f}, at recall 0.5 = {prec_at(auc, .5, prev):.2f}")


# ---------------------------------------------------------------- causal account features
def causal_mean_diff(col):
    """x minus the mean of the account's PAST sessions (needs >= 5); cold start -> 0 ('no deviation')."""
    s, g = F[col].loc[order], tr.account_id.loc[order]
    past = s.groupby(g).transform(lambda x: x.shift(1).expanding(min_periods=5).mean())
    return (s - past).reindex(F.index).fillna(0.0)


CUR = ["sensor_consistency", "handshake_ms", "retry_count", "n_sensors", "n_perm", "mean_var", "min_var"]
REL_BASES = ["sensor_consistency", "handshake_ms", "retry_count", "mean_var", "n_perm", "n_sensors"]
REL = []
for c in REL_BASES:
    F[f"{c}__rel"] = causal_mean_diff(c)
    REL.append(f"{c}__rel")
F["log_hs"] = np.log1p(tr.handshake_ms)
for c, n in [("sensor_consistency", "acc_sc"), ("log_hs", "acc_hs")]:  # account profile for the router
    s, g = F[c].loc[order], tr.account_id.loc[order]
    F[n] = s.groupby(g).transform(lambda x: x.shift(1).expanding(min_periods=5).mean()).reindex(F.index)
PROFILE = F[["acc_sc", "acc_hs"]].values
acct_bad = pd.Series(y).groupby(groups).transform("mean").values > 0.5  # train-time label only


def summarize(yt, p):
    pr, rc, _ = precision_recall_curve(yt, p)
    top = lambda f: yt[p >= np.quantile(p, 1 - f)].sum() / yt.sum()
    return {"AUC": roc_auc_score(yt, p), "AP": average_precision_score(yt, p),
            "prec@recall30": pr[rc >= 0.3].max(), "recall@1%": top(0.01), "recall@2%": top(0.02)}


def cv(cols, model_fn, normal_only, seeds=(0, 1, 2)):
    X, out = F[cols].values, []
    for sd in seeds:
        oof = np.zeros(len(y))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(X, y, groups):
            fold_bad = pd.Series(y[a]).groupby(groups[a]).transform("mean").values > 0.5
            tr_idx = a[~fold_bad] if normal_only else a
            oof[b] = model_fn().fit(X[tr_idx], y[tr_idx]).predict_proba(X[b])[:, 1]
        out.append(summarize(y[normal], oof[normal]))
    return pd.DataFrame(out).mean()


# ---------------------------------------------------------------- B. pooled vs normal-only
print("\n== B. evaluated on NORMAL accounts only (mean of 3 fold-assignment seeds)")
rows = {
    "pooled LR, 7 features (shipped v1)": cv(CUR, e.make_lr, False),
    "pooled LR, 7 + account-relative": cv(CUR + REL, e.make_lr, False),
    "normal-only LR, 7 features": cv(CUR, e.make_lr, True),
    "normal-only LR, 7 + account-relative": cv(CUR + REL, e.make_lr, True),
    "normal-only HGB, 7 + account-relative": cv(CUR + REL, e.make_hgb, True),
}
print(pd.DataFrame(rows).T.round(3).to_string())
print("   (normal-only training uses labels to decide which accounts are 'normal': not deployable by itself; see C)")


# ---------------------------------------------------------------- C. routed model, no labels at serve time
def run_routed(seed):
    X = F[CUR + REL].values
    pool, norm, pbad = np.zeros(len(y)), np.zeros(len(y)), np.full(len(y), np.nan)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        fold_bad = pd.Series(y[a]).groupby(groups[a]).transform("mean").values > 0.5
        pool[b] = e.make_lr().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        norm[b] = e.make_lr().fit(X[a][~fold_bad], y[a][~fold_bad]).predict_proba(X[b])[:, 1]
        ok = ~np.isnan(PROFILE[a]).any(1)
        router = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(PROFILE[a][ok], fold_bad[ok])
        okb = ~np.isnan(PROFILE[b]).any(1)
        pbad[b[okb]] = router.predict_proba(PROFILE[b][okb])[:, 1]
    routed = np.where(np.isnan(pbad) | (pbad > 0.5), pool, norm)  # unknown account -> pooled model
    oracle = np.where(acct_bad, pool, norm)
    return pool, routed, oracle, pbad


print("\n== C. routed vs pooled on normal accounts, per seed   [AP | prec@recall30 | recall@2%]")
agg = {"pooled": [], "routed": [], "oracle": []}
for seed in range(5):
    pool, routed, oracle, pbad = run_routed(seed)
    line = f"   seed {seed}: "
    for nm, p in (("pooled", pool), ("routed", routed), ("oracle", oracle)):
        s = summarize(y[normal], p[normal])
        s.update(AP_all=average_precision_score(y, p), AUC_all=roc_auc_score(y, p))
        agg[nm].append(s)
        line += f"{nm} {s['AP']:.3f}|{s['prec@recall30']:.3f}|{s['recall@2%']:.3f}   "
    print(line)
print("   mean over seeds:\n" + pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in agg.items()}).T.round(3).to_string())
print("   oracle = routing with the TRUE account type (upper bound); routed AUC can exceed it because the two"
      " models' probabilities are on different scales")

# ---------------------------------------------------------------- D. router on the unlabelled stream
print("\n== D. router applied to the unlabelled stream")
st = pd.read_csv(HERE.parent / "data" / "stream_sessions.csv")
st["sc"] = pd.to_numeric(st.sensor_consistency, errors="coerce")
st["hs"] = np.log1p(pd.to_numeric(st.handshake_ms, errors="coerce"))
for c, n in [("sc", "acc_sc"), ("hs", "acc_hs")]:
    st[n] = st.groupby("account_id")[c].transform(lambda x: x.shift(1).expanding(min_periods=5).mean())
okt = ~np.isnan(PROFILE).any(1)
router = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(PROFILE[okt], acct_bad[okt])
ok = st[["acc_sc", "acc_hs"]].notna().all(1)
st["p_bad"] = np.nan
st.loc[ok, "p_bad"] = router.predict_proba(st.loc[ok, ["acc_sc", "acc_hs"]].values)[:, 1]
st["route"] = np.where(st.p_bad.isna(), "cold-start", np.where(st.p_bad > 0.5, "bad-account path", "normal path"))
print("   sessions per route:", st.route.value_counts().to_dict())
g = st.groupby("account_id").agg(n=("route", "size"), share_bad_path=("route", lambda r: (r == "bad-account path").mean()),
                                 mean_consistency=("sc", "mean"), mean_handshake_ms=("hs", lambda x: np.expm1(x).mean()))
print("   accounts with any session on the bad-account path:")
print(g[g.share_bad_path > 0].round(2).to_string())
print("   previously-ambiguous accounts:")
print(g.loc[["acct_0038", "acct_0119", "acct_0130"]].round(2).to_string())
