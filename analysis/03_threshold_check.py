"""How do the frozen per-route alert thresholds behave on normal vs bad accounts (out-of-fold)?
PYTHONPATH=src python analysis/03_threshold_check.py   (stacked over the 5 CV seeds)"""
import warnings

import numpy as np
import pandas as pd

from gcapp_risk import train

warnings.filterwarnings("ignore")
df, y, groups = train.load_train()
X = train.featurize_train(df)
_, _, oofs = train.cross_validate(X, y, groups)
thr, _ = train.route_thresholds(y, oofs)
bad = train.account_is_bad(y, groups)
route = np.concatenate([r for r, _ in oofs])
score = np.concatenate([s for _, s in oofs])
yy, bb, gg = np.tile(y, len(oofs)), np.tile(bad, len(oofs)), np.tile(groups, len(oofs))
flag = score >= np.where(route == "normal", thr["normal"]["value"], thr["pooled"]["value"])


def report(name, m):
    tp = int((flag[m] & (yy[m] == 1)).sum())
    n = int(flag[m].sum())
    print(f"{name:<24} rows/seed={m.sum() // len(oofs):>6} pos/seed={yy[m].sum() // len(oofs):>4} "
          f"flagged/seed={n / len(oofs):>7.1f} precision={tp / max(n, 1):.2f} recall={tp / max(yy[m].sum(), 1):.2f}")


print("thresholds:", {k: round(v["value"], 4) for k, v in thr.items()})
report("all accounts", np.ones(len(yy), bool))
report("bad accounts (6)", bb)
report("normal accounts (134)", ~bb)
print("\n== normal accounts: what each alert budget buys (rank-based, ignores thresholds)")
for frac in (0.005, 0.01, 0.02, 0.05):
    t = np.quantile(score[~bb], 1 - frac)
    m = ~bb & (score >= t)
    print(f"top {frac:.1%}: precision={yy[m].mean():.2f} recall={yy[m].sum() / yy[~bb].sum():.2f}")
a = pd.DataFrame({"acct": gg, "y": yy, "flag": flag, "bad": bb, "route": route}).groupby("acct").agg(
    n=("y", "size"), pos=("y", "sum"), flagged=("flag", "sum"), bad=("bad", "first"))
n = a[~a.bad]
print(f"\nnormal accounts: {len(n)}; with >=1 flag: {(n.flagged > 0).sum()}; with >=1 positive: {(n.pos > 0).sum()}; "
      f"flags in the top-5 accounts: {n.flagged.nlargest(5).sum()} of {n.flagged.sum()}")
