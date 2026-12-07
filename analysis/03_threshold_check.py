"""How does the frozen alert threshold behave on normal vs bad accounts (out-of-fold)?
PYTHONPATH=src python analysis/03_threshold_check.py"""
import numpy as np
import pandas as pd

from gcapp_risk import train

df, y, groups = train.load_train()
_, _, oof = train.cross_validate(df, y, groups)
thr = train.pick_threshold(y, oof)["value"]
bad = pd.Series(y).groupby(groups).transform("mean").to_numpy() > 0.5


def report(name, mask, t):
    yy, pp = y[mask], oof[mask]
    flag = pp >= t
    tp = int((flag & (yy == 1)).sum())
    prec = tp / flag.sum() if flag.sum() else float("nan")
    print(f"{name:<22} thr={t:.3f} rows={mask.sum():>6} pos={yy.sum():>4} flagged={flag.sum():>5} "
          f"({flag.mean():.1%}) TP={tp:>4} precision={prec:.2f} recall={tp / yy.sum():.2f}")


print("== frozen threshold (max F1 over ALL out-of-fold scores)")
report("all accounts", np.ones(len(y), bool), thr)
report("bad accounts (6)", bad, thr)
report("normal accounts (134)", ~bad, thr)

print("\n== normal accounts only: what each alert budget buys")
yn, pn = y[~bad], oof[~bad]
for frac in (0.005, 0.01, 0.02, 0.05):
    t = np.quantile(pn, 1 - frac)
    report(f"top {frac:.1%} of normal", ~bad, t)

print("\n== per-account: who gets flagged at the frozen threshold?")
acct = pd.DataFrame({"acct": groups, "y": y, "flag": oof >= thr, "bad": bad})
a = acct.groupby("acct").agg(n=("y", "size"), pos=("y", "sum"), flagged=("flag", "sum"), bad=("bad", "first"))
print("bad accounts:\n", a[a.bad].sort_values("pos", ascending=False).to_string())
n = a[~a.bad]
print(f"normal accounts: {len(n)}; with >=1 flag: {(n.flagged > 0).sum()}; with >=1 positive: {(n.pos > 0).sum()}; "
      f"flags concentrated in top-5 accounts: {n.flagged.nlargest(5).sum()} of {n.flagged.sum()}")
