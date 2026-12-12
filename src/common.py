"""Shared setup: data loading, features, and evaluation functions used by the model scripts."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

FOODS = ["maize_meal", "bread", "veg_oil", "milk"]
HORIZONS = (1, 2, 3)
WINDOWS = {"2019-2020": ("2019-01-01", "2020-12-01"),
           "2021-2022": ("2021-01-01", "2022-12-01"),
           "2023-2024": ("2023-01-01", "2024-12-01")}

BASE = ["ret1", "ret3", "ret6", "ret12", "month"]
FUEL = ["diesel_ret1", "diesel_ret3"]
FX = ["fx_ret1", "fx_ret3"]
RAIN = ["rain_anom", "rain_anom_3m", "rain_anom_6m"]
FEATURE_SETS = {"price_only": BASE, "+fuel": BASE + FUEL, "+rain": BASE + RAIN,
                "all": BASE + FUEL + FX + RAIN}


def add_rain_anomaly(data):
    """Rainfall minus the average of the same calendar month in EARLIER years only (no leakage)."""
    clim = data.groupby(data.index.month)["rain_mm"].transform(lambda s: s.expanding().mean().shift(1))
    data["rain_anom"] = data["rain_mm"] - clim
    return data


def load_master():
    data = pd.read_csv(PROC / "nairobi_model_data.csv", parse_dates=["month"], index_col="month")
    return add_rain_anomaly(data)


def build_X(data, food):
    """Features known at the forecast origin (only past and present values)."""
    s = data[food]
    X = pd.DataFrame(index=data.index)
    for k in (1, 3, 6, 12):
        X[f"ret{k}"] = np.log(s / s.shift(k))
    X["diesel_ret1"] = np.log(data["diesel"] / data["diesel"].shift(1))
    X["diesel_ret3"] = np.log(data["diesel"] / data["diesel"].shift(3))
    X["fx_ret1"] = np.log(data["usd_kes"] / data["usd_kes"].shift(1))
    X["fx_ret3"] = np.log(data["usd_kes"] / data["usd_kes"].shift(3))
    X["rain_anom"] = data["rain_anom"]
    X["rain_anom_3m"] = data["rain_anom"].rolling(3).mean()
    X["rain_anom_6m"] = data["rain_anom"].rolling(6).mean()
    X["month"] = data.index.month
    return X


def _mape(a, p):
    ok = ~np.isnan(a) & ~np.isnan(p)
    return np.mean(np.abs(a[ok] - p[ok]) / a[ok]) * 100


def naive_scores(data, food, windows=WINDOWS):
    """Forecast = the price h months earlier."""
    s = data[food]
    rows = []
    for h in HORIZONS:
        m = [_mape(s.loc[s[a:b].index].values, s.loc[s[a:b].index - pd.DateOffset(months=h)].values)
             for a, b in windows.values()]
        rows.append({"food": food, "model": "naive", "h": h, "naive": float(np.mean(m))})
    return pd.DataFrame(rows)


def evaluate(data, food, make_model, label, seeds=(0, 1, 2), windows=WINDOWS):
    """Boosted-tree models predicting the log price change; trained only on data known before each window."""
    s = data[food]
    X = build_X(data, food)
    out = []
    for h in HORIZONS:
        tgt = np.log(s.shift(-h) / s).rename("target")
        row = {"food": food, "model": label, "h": h}
        for name, cols in FEATURE_SETS.items():
            vals = []
            for seed in seeds:
                m_list = []
                for ws, we in windows.values():
                    tm = s[ws:we].index
                    o = tm - pd.DateOffset(months=h)
                    tr = pd.concat([X[cols], tgt], axis=1)
                    tr = tr[(tr.index + pd.DateOffset(months=h)) < pd.Timestamp(ws)].dropna(subset=["target"])
                    model = make_model(seed).fit(tr[cols], tr["target"])
                    p = s.loc[o].values * np.exp(model.predict(X.loc[o, cols]))
                    m_list.append(_mape(s.loc[tm].values, p))
                vals.append(np.mean(m_list))
            row[name] = float(np.mean(vals))
        out.append(row)
    return pd.DataFrame(out)


def rule_scores(data, food, windows=WINDOWS):
    """Rainfall rule of thumb: naive price times the average past change after dry / not-dry spells."""
    s = data[food]
    sig = data["rain_anom"].rolling(6).mean()
    rows = []
    for h in HORIZONS:
        tgt = np.log(s.shift(-h) / s)
        m_list = []
        for ws, we in windows.values():
            tr = pd.DataFrame({"sig": sig, "tgt": tgt})
            tr = tr[(tr.index + pd.DateOffset(months=h)) < pd.Timestamp(ws)].dropna()
            means = tr.groupby(tr["sig"] < 0)["tgt"].mean()
            tm = s[ws:we].index
            o = tm - pd.DateOffset(months=h)
            chg = (sig.loc[o] < 0).map(lambda g: means.get(g, 0.0)).values
            chg = np.where(sig.loc[o].isna().values, 0.0, chg)
            m_list.append(_mape(s.loc[tm].values, s.loc[o].values * np.exp(chg)))
        rows.append({"food": food, "model": "rainfall rule", "h": h, "MAPE": float(np.mean(m_list))})
    return pd.DataFrame(rows)


def make_xgb(seed):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=seed)


def make_lgbm(seed):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=200, max_depth=2, num_leaves=4, learning_rate=0.05, subsample=0.8,
                         subsample_freq=1, min_child_samples=10, random_state=seed, verbose=-1)
