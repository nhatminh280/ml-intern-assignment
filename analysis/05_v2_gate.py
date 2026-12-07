"""Go/no-go gate for v2: routed model vs the shipped v1 model, both through the PRODUCTION code path
(features.featurize + scoring.fit + train.cross_validate), same 5 grouped-CV seeds.

    PYTHONPATH=src python analysis/05_v2_gate.py

Note on baselines: analysis/04 compared against a prototype 'pooled LR on 7+relative features'. The real
v1 is the plain 7-feature LR; its row here reproduces train.py's published CV (AP_normal 0.121).
"""
import warnings

import pandas as pd

from gcapp_risk import features, train

warnings.filterwarnings("ignore")
df, y, g = train.load_train()
X = train.featurize_train(df)
for name, kw in [("routed, pooled path = 7 plain features", {"pooled_cols": features.MODEL_FEATURES}),
                 ("routed, pooled path = 7 + relative (default)", {})]:
    routed, v1, _ = train.cross_validate(X, y, g, kw)
    print(f"== {name}  (mean/std over 5 seeds)")
    print(pd.DataFrame({"routed": routed.mean(), "v1": v1.mean(), "routed_sd": routed.std(), "v1_sd": v1.std()}).round(3).to_string())
