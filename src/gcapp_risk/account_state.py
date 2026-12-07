"""Per-account running baseline, used identically by training (replay in event_ts order) and serving
(arrival order).

For every tracked field we keep the count and the sum of the NON-NaN values seen so far. `observe`
returns, for each row, the mean of the account's PREVIOUS sessions (NaN until `min_history` prior
observations exist) and only then adds the row's own values. So a row never sees itself, and a NaN
field neither contributes to nor consumes history. This is exactly
`groupby(account).shift(1).expanding(min_periods=min_history).mean()` (tests/test_account_state.py).

State is in memory and lost on restart: every account then starts cold again.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


class AccountState:
    def __init__(self, fields: Sequence[str], min_history: int):
        self.fields = list(fields)
        self.min_history = min_history
        self._n: dict[str, np.ndarray] = {}
        self._sum: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._n)

    def observe(self, account_ids: Sequence, values: pd.DataFrame) -> pd.DataFrame:
        """Rows in arrival order -> past means (same index/columns as `values[fields]`).

        A blank/missing account id has no history to read or write: its row gets NaN baselines.
        """
        vals = values[self.fields].to_numpy(dtype=float)
        past = np.full(vals.shape, np.nan)
        for i, acct in enumerate(account_ids):
            if not isinstance(acct, str) or not acct.strip():
                continue
            n = self._n.setdefault(acct, np.zeros(len(self.fields)))
            s = self._sum.setdefault(acct, np.zeros(len(self.fields)))
            ok = n >= self.min_history
            past[i, ok] = s[ok] / n[ok]
            seen = ~np.isnan(vals[i])
            n[seen] += 1
            s[seen] += vals[i, seen]
        return pd.DataFrame(past, index=values.index, columns=self.fields)
