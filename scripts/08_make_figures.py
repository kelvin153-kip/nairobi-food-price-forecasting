"""Step 8. Regenerate all report figures (figures/fig1 ... fig8) from the processed data and results tables.

Needs the outputs of steps 1-6 (data/processed/*.csv, results/model_results.csv, results/classical_results.csv).
"""
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as c

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
NAVY, AMB, TEAL, RED = "#14213D", "#E09F1F", "#2A9D8F", "#C8553D"
FIG = c.ROOT / "figures"
FIG.mkdir(exist_ok=True)
NAMES = {"maize_meal": "Maize meal (2 kg)", "bread": "Bread (500 g)",
         "veg_oil": "Vegetable oil (per litre)", "milk": "Fresh milk (500 ml)"}
H = ["1 month", "2 months", "3 months"]

data = c.load_master()
boost = pd.read_csv(c.RESULTS / "model_results.csv")
classic = pd.read_csv(c.RESULTS / "classical_results.csv")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def mape_of(df, food, model, features=None, best=False):
    d = df[(df["food"] == food) & (df["model"] == model)]
    if features:
        d = d[d["features"] == features]
    if best:
        return d.groupby("h")["MAPE"].min().values
    return d.sort_values("h")["MAPE"].values


# Figure 1: price history
fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for a, f in zip(ax.flat, c.FOODS):
    a.plot(data.index, data[f], color=NAVY, lw=1.4)
    a.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-07-31"), color=AMB, alpha=0.35)
    a.set_title(NAMES[f]); a.set_ylabel("KES")
ax[0, 0].text(pd.Timestamp("2025-04-01"), ax[0, 0].get_ylim()[1] * 0.93, "2025 gap", ha="center", fontsize=9)
fig.suptitle("Nairobi retail prices, January 2005 to September 2026 (FEWS NET)", y=0.99)
save(fig, "fig1_price_history.png")

# Figure 2: maize meal, all main models
naive = {f: mape_of(boost, f, "naive") for f in c.FOODS}
rule = {f: mape_of(boost, f, "rainfall rule") for f in c.FOODS}
xgb = {f: mape_of(boost[boost["model"] == "XGBoost"].assign(model="XGBoost"), f, "XGBoost", best=True) for f in c.FOODS}
arima = mape_of(classic, "maize_meal", "ARIMA(1, 1, 0)")
models = {"Naive": naive["maize_meal"], "ARIMA (1,1,0)": arima, "Rainfall rule": rule["maize_meal"],
          "XGBoost (best set)": xgb["maize_meal"]}
fig, ax = plt.subplots(figsize=(10, 5.2)); w = 0.2
for i, ((k, v), col) in enumerate(zip(models.items(), [NAVY, TEAL, AMB, RED])):
    b = ax.bar(np.arange(3) + (i - 1.5) * w, v, w, label=k, color=col); ax.bar_label(b, fmt="%.1f", fontsize=9, padding=2)
ax.set_xticks(range(3)); ax.set_xticklabels(H); ax.set_ylabel("Average MAPE (%), lower is better")
ax.set_title("Maize meal: no model beats the naive forecast"); ax.legend(frameon=False, ncol=4, loc="upper left"); ax.set_ylim(0, 12.5)
fig.text(0.01, 0.01, "Prophet (about 20 to 22%) is off the scale. Average of three test windows.", fontsize=8.5)
save(fig, "fig2_maize_meal_models.png")

# Figure 3: four foods
fig, ax = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
for a, f in zip(ax, c.FOODS):
    for i, (v, col, lab) in enumerate([(naive[f], NAVY, "Naive"), (rule[f], AMB, "Rainfall rule"), (xgb[f], RED, "XGBoost (best set)")]):
        a.bar(np.arange(3) + (i - 1) * 0.26, v, 0.26, color=col, label=lab)
    a.set_xticks(range(3)); a.set_xticklabels(["1m", "2m", "3m"]); a.set_title(NAMES[f].split(" (")[0])
ax[0].set_ylabel("Average MAPE (%)"); ax[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("Naive wins for all four foods at every horizon")
save(fig, "fig3_four_foods.png")

# Figure 4: effect of adding all drivers (XGBoost)
fig, ax = plt.subplots(figsize=(10, 5.2)); w = 0.2
for i, f in enumerate(c.FOODS):
    d = boost[(boost["food"] == f) & (boost["model"] == "XGBoost")]
    gain = d[d["features"] == "price_only"].sort_values("h")["MAPE"].values - d[d["features"] == "all"].sort_values("h")["MAPE"].values
    b = ax.bar(np.arange(3) + (i - 1.5) * w, gain, w, label=NAMES[f].split(" (")[0], color=[NAVY, TEAL, AMB, RED][i])
    ax.bar_label(b, fmt="%.1f", fontsize=9, padding=2)
ax.axhline(0, color="#333", lw=1); ax.set_xticks(range(3)); ax.set_xticklabels(H)
ax.set_ylabel("MAPE points saved by adding drivers"); ax.set_title("Fuel, exchange rate and rainfall help three foods and hurt milk")
ax.legend(frameon=False, ncol=4, loc="lower left")
fig.text(0.01, 0.01, "XGBoost with all drivers versus price-only. Positive = lower error with drivers.", fontsize=8.5)
save(fig, "fig4_driver_effect.png")

# Figure 5: autocorrelation of monthly changes
fig, ax = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
for a, f in zip(ax, c.FOODS):
    ch = data[f].pct_change(fill_method=None)
    ac = [ch.corr(ch.shift(l)) for l in range(1, 13)]
    a.bar(range(1, 13), ac, color=NAVY); n = ch.notna().sum(); bound = 2 / np.sqrt(n)
    a.axhline(bound, color=RED, ls="--", lw=1); a.axhline(-bound, color=RED, ls="--", lw=1)
    a.set_title(NAMES[f].split(" (")[0]); a.set_xlabel("lag (months)")
ax[0].set_ylabel("autocorrelation"); fig.suptitle("Monthly price changes are barely related to earlier changes (dashed = rough noise bound)")
save(fig, "fig5_autocorrelation.png")

# Figure 6: rainfall seasonality
fig, ax = plt.subplots(figsize=(9, 4.5))
clim = data["rain_mm"].groupby(data.index.month).mean()
ax.bar(range(1, 13), clim.values, color=TEAL); ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_ylabel("mm per month"); ax.set_title("Average monthly rainfall, Trans Nzoia, Uasin Gishu and Nakuru (2005 to 2026)")
save(fig, "fig6_rainfall_seasonality.png")

# Figure 7: effect of two flagged values on the naive forecast
def naive_avg(d, food):
    return c.naive_scores(d, food)["naive"].values
d_oil = data.copy(); d_oil.loc["2024-07-01", "veg_oil"] = 600.0
d_mz = data.copy(); d_mz.loc["2024-01-01", "maize_meal"] = 147.0
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False); w = 0.35
for a, (title, orig, repl) in zip(ax, [("Vegetable oil: July 2024 value 339 vs 600", naive_avg(data, "veg_oil"), naive_avg(d_oil, "veg_oil")),
                                       ("Maize meal: January 2024 value 195 vs 147", naive_avg(data, "maize_meal"), naive_avg(d_mz, "maize_meal"))]):
    b1 = a.bar(np.arange(3) - w / 2, orig, w, label="as recorded", color=NAVY); b2 = a.bar(np.arange(3) + w / 2, repl, w, label="value replaced", color=AMB)
    a.bar_label(b1, fmt="%.1f", fontsize=9, padding=2); a.bar_label(b2, fmt="%.1f", fontsize=9, padding=2)
    a.set_xticks(range(3)); a.set_xticklabels(H); a.set_title(title, fontsize=11); a.legend(frameon=False)
ax[0].set_ylabel("Naive forecast error, average MAPE (%)")
fig.suptitle("One value can move the error a lot (naive forecast)")
save(fig, "fig7_flagged_values.png")

# Figure 8: Prophet versus actual (maize meal, 1 month ahead, 2021-2022)
from prophet import Prophet
s = data["maize_meal"]; ly = np.log(s["2006-01-01":"2024-12-01"])
months = s["2021-01-01":"2022-12-01"].index; preds = []
for t in months:
    o = t - pd.DateOffset(months=1); hist = ly[ly.index <= o]
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, changepoint_prior_scale=0.05)
    m.fit(pd.DataFrame({"ds": hist.index, "y": hist.values}))
    preds.append(float(np.exp(m.predict(m.make_future_dataframe(periods=1, freq="MS"))["yhat"].iloc[-1])))
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(months, s.loc[months], color=NAVY, lw=2, label="actual"); ax.plot(months, s.shift(1).loc[months], color=TEAL, lw=1.5, ls="--", label="naive")
ax.plot(months, preds, color=RED, lw=1.8, label="Prophet, one month ahead"); ax.set_ylabel("KES (2 kg)"); ax.legend(frameon=False)
ax.set_title("Maize meal 2021 to 2022: Prophet against actual and naive"); save(fig, "fig8_prophet_vs_actual.png")
print("figures written:", sorted(p.name for p in FIG.glob("fig*.png")))
