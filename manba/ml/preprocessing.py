"""Data loading and cleaning. Every statistic here is fitted on training rows only."""
import re

import numpy as np
import pandas as pd

SEED = 42
TARGET = "Sales_Revenue"
FEATURES = ["Temperature", "Humidity", "Is_Weekend", "Rain_mm"]

# [snippet:mixed_type]
# Assumption (documented in the UI): representative millimetres for each text category.
RAIN_MAP = {"none": 0.0, "light": 5.0, "moderate": 15.0, "heavy": 30.0, "extreme": 45.0}
MM_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*mm\s*$", re.IGNORECASE)


def load_raw(path):
    # pandas treats the string "None" as NaN by default. Here "None" means "no rain",
    # so default NA detection is disabled and only empty cells count as missing.
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def parse_rain(value):
    """'12.3mm' -> 12.3, 'Light' -> 5.0, anything unknown -> NaN."""
    text = str(value).strip()
    match = MM_PATTERN.match(text)
    if match:
        return float(match.group(1))
    return RAIN_MAP.get(text.lower(), np.nan)


def fix_mixed_types(df):
    out = df.copy()
    out["Rain_mm"] = out["Rainfall_Intensity"].map(parse_rain).astype(float)
    return out
# [/snippet]


# [snippet:outliers]
class OutlierRule:
    """Temperature-aware IQR fences.

    Sales follow a U-shape over temperature, so one global IQR fence deletes real
    cold-day sales. Fences are therefore computed inside 10 degree bins.
    """

    T_VALID = (-10.0, 50.0)  # physical domain rule for sensor errors

    def __init__(self, width=10.0, k=3.0, min_rows=30):
        self.width, self.k, self.min_rows = width, k, min_rows

    def _fence(self, q1, q3):
        return q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)

    def fit(self, train):
        base = train[self.valid_temperature(train) & train[TARGET].notna()]
        groups = base.groupby(np.floor(base["Temperature"] / self.width))[TARGET]
        q1, q3, size = groups.quantile(0.25), groups.quantile(0.75), groups.size()
        low, high = self._fence(q1[size >= self.min_rows], q3[size >= self.min_rows])
        self.bins_ = low.index.to_numpy()
        self.low_, self.high_ = low.to_numpy(), high.to_numpy()
        # Fallback for rows whose temperature is missing.
        self.global_ = self._fence(base[TARGET].quantile(0.25), base[TARGET].quantile(0.75))
        return self

    def valid_temperature(self, df):
        return df["Temperature"].isna() | df["Temperature"].between(*self.T_VALID)

    def bounds(self, temperature):
        t = np.asarray(temperature, dtype=float)
        low = np.full(t.shape, self.global_[0])
        high = np.full(t.shape, self.global_[1])
        known = ~np.isnan(t)
        key = np.floor(t[known] / self.width)
        nearest = np.abs(key[:, None] - self.bins_[None, :]).argmin(axis=1)
        low[known], high[known] = self.low_[nearest], self.high_[nearest]
        return low, high

    def mask(self, df):
        """True for rows to keep."""
        low, high = self.bounds(df["Temperature"])
        sales = df[TARGET].to_numpy()
        return self.valid_temperature(df).to_numpy() & (sales >= low) & (sales <= high)

    def clean(self, df):
        return df[self.mask(df)]


def leakage_free_folds(frame, splitter, labels=None):
    """CV indices where outlier fences are fitted on each fold's training part only."""
    folds = []
    for train_idx, valid_idx in splitter.split(frame, labels):
        rule = OutlierRule().fit(frame.iloc[train_idx])
        folds.append((
            train_idx[rule.mask(frame.iloc[train_idx])],
            valid_idx[rule.mask(frame.iloc[valid_idx])],
        ))
    return folds
# [/snippet]
