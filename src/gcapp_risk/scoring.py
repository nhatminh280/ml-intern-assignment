"""The routed model: one artifact object used by training CV, the final fit and the pipeline.

    featurized row ──> account has a baseline? ──no──> pooled model            route "cold_start"
                          │yes
                          └─> router (LR on the account profile, no labels needed at serve time)
                                 ├─ looks like a bad account ──> pooled model   route "bad_profile"
                                 └─ looks normal ─────────────> normal model    route "normal"

The pooled model is trained on every account; the normal model only on accounts that are not
"bad" (a train-time label rule), because in a pooled fit the 6 bad accounts dominate the weights.
Scores of the two models are on different scales, hence one alert threshold per model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features

ROUTES = ("normal", "bad_profile", "cold_start")
ROUTER_CUTOFF = 0.5  # P(bad account) above this -> bad_profile


def _lr(imputer: bool = True) -> Pipeline:
    steps = [SimpleImputer(strategy="median")] if imputer else []
    return make_pipeline(*steps, StandardScaler(), LogisticRegression(max_iter=1000))


@dataclass
class RoutedModel:
    pooled: Pipeline
    normal: Pipeline
    router: Pipeline
    pooled_cols: list
    normal_cols: list

    def route(self, X: pd.DataFrame) -> np.ndarray:
        prof = X[features.PROFILE_FEATURES]
        cold = prof.isna().any(axis=1).to_numpy()
        route = np.full(len(X), "cold_start", dtype=object)
        if (~cold).any():
            p_bad = self.router.predict_proba(prof[~cold])[:, 1]
            route[~cold] = np.where(p_bad > ROUTER_CUTOFF, "bad_profile", "normal")
        return route

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Featurized rows -> (route, risk score)."""
        route = self.route(X)
        score = np.zeros(len(X))
        use_normal = route == "normal"
        if use_normal.any():
            score[use_normal] = self.normal.predict_proba(X.loc[use_normal, self.normal_cols])[:, 1]
        if (~use_normal).any():
            score[~use_normal] = self.pooled.predict_proba(X.loc[~use_normal, self.pooled_cols])[:, 1]
        return route, score


def fit(X: pd.DataFrame, y: np.ndarray, bad_account: np.ndarray, pooled_cols=None, normal_cols=None) -> RoutedModel:
    """`bad_account`: per-row bool, a TRAIN-TIME label rule (account positive rate > 0.5)."""
    # Pooled path also gets the relative features: it serves bad-profile accounts AND the sessions
    # of warm normal accounts the router sent here; with 7 plain features routed AP_normal was 0.140
    # vs 0.168 (analysis/05_v2_gate.py). Cold-start rows have REL=0, i.e. behave like the plain model.
    pooled_cols = list(pooled_cols or features.MODEL_FEATURES + features.REL_FEATURES)
    normal_cols = list(normal_cols or features.MODEL_FEATURES + features.REL_FEATURES)
    pooled = _lr().fit(X[pooled_cols], y)
    normal = _lr().fit(X.loc[~bad_account, normal_cols], y[~bad_account])
    warm = X[features.PROFILE_FEATURES].notna().all(axis=1).to_numpy()
    router = _lr(imputer=False).fit(X.loc[warm, features.PROFILE_FEATURES], bad_account[warm])
    return RoutedModel(pooled, normal, router, pooled_cols, normal_cols)
