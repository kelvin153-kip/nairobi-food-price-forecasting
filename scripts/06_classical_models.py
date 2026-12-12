"""Step 6. Classical time series models: ARIMA(1,1,0), SARIMA(1,1,0)(1,0,0,12) and Prophet, for all four foods.

Parameters are estimated once on data before each test window (ARIMA/SARIMA) or refitted at every forecast
origin (Prophet); model settings are fixed in advance and were not tuned on the test windows.
Output: results/classical_results.csv
"""
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as c
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)


def arima_scores(data, food, order, sorder=(0, 0, 0, 0), label=None):
    s = data[food]
    ly = np.log(s["2006-01-01":"2024-12-01"]).asfreq("MS")
    rows = []
    for h in c.HORIZONS:
        mapes = []
        for ws, we in c.WINDOWS.values():
            res = ARIMA(ly[ly.index < pd.Timestamp(ws)], order=order, seasonal_order=sorder).fit()
            errs = []
            for t in s[ws:we].index:
                o = t - pd.DateOffset(months=h)
                p = np.exp(res.apply(ly[ly.index <= o]).forecast(h).iloc[-1])
                errs.append(abs(s.loc[t] - p) / s.loc[t])
            mapes.append(np.mean(errs) * 100)
        rows.append({"food": food, "model": label or f"ARIMA{order}", "h": h, "MAPE": float(np.mean(mapes))})
    return pd.DataFrame(rows)


def prophet_scores(data, food):
    s = data[food]
    ly = np.log(s["2006-01-01":"2024-12-01"])

    def fc(origin):
        hist = ly[ly.index <= origin]
        m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                    changepoint_prior_scale=0.05)
        m.fit(pd.DataFrame({"ds": hist.index, "y": hist.values}))
        return np.exp(m.predict(m.make_future_dataframe(periods=3, freq="MS"))["yhat"].tail(3).values)

    errs = {h: [] for h in c.HORIZONS}
    for ws, we in c.WINDOWS.values():
        tm = s[ws:we].index
        origins = pd.date_range(tm[0] - pd.DateOffset(months=3), tm[-1] - pd.DateOffset(months=1), freq="MS")
        cache = {o: fc(o) for o in origins}
        for h in c.HORIZONS:
            errs[h].append(np.mean([abs(s.loc[t] - cache[t - pd.DateOffset(months=h)][h - 1]) / s.loc[t]
                                    for t in tm]) * 100)
    return pd.DataFrame([{"food": food, "model": "Prophet", "h": h, "MAPE": float(np.mean(errs[h]))}
                         for h in c.HORIZONS])


if __name__ == "__main__":
    data = c.load_master()
    parts = []
    for f in c.FOODS:
        print("running", f)
        parts += [arima_scores(data, f, (1, 1, 0)),
                  arima_scores(data, f, (1, 1, 0), (1, 0, 0, 12), label="SARIMA(1,1,0)(1,0,0,12)"),
                  prophet_scores(data, f)]
    res = pd.concat(parts, ignore_index=True)
    c.RESULTS.mkdir(exist_ok=True)
    res.to_csv(c.RESULTS / "classical_results.csv", index=False)
    print(res.pivot_table(index=["food", "model"], columns="h", values="MAPE").round(1).to_string())
