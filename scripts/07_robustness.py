"""Step 7. Robustness checks (XGBoost and naive).

A. Vegetable oil, July 2024 (339 between months at 600): original vs replaced by 600.
B. Maize meal, January 2024 (195 between 155 and 139): original vs replaced by their average (147).
C. Rainfall: simple average of three counties vs area-weighted average (maize meal).
D. A short check on Aug 2025 - Sep 2026, the months after the data gap (11-13 forecasts per food).
These are sensitivity analyses: the replacement values were chosen after looking at the data, so the originals
stay in the main results.
Output: printed tables and results/robustness_results.txt
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as c

data = c.load_master()
log = []


def show(title, df):
    text = f"\n{title}\n{df.round(1).to_string(index=False)}"
    print(text)
    log.append(text)


def both(d, food, windows=c.WINDOWS):
    show(f"  naive ({food})", c.naive_scores(d, food, windows))
    show(f"  XGBoost ({food})", c.evaluate(d, food, c.make_xgb, "XGBoost", windows=windows))


# A. vegetable oil outlier
print("== A. Vegetable oil, July 2024 ==")
d = data.copy()
print("original:", d.loc["2024-07-01", "veg_oil"])
both(d, "veg_oil")
d.loc["2024-07-01", "veg_oil"] = 600.0
print("replaced by 600")
both(d, "veg_oil")

# B. maize meal outlier
print("== B. Maize meal, January 2024 ==")
d = data.copy()
both(d, "maize_meal")
d.loc["2024-01-01", "maize_meal"] = 147.0
print("replaced by 147")
both(d, "maize_meal")

# C. area-weighted rainfall
print("== C. Area-weighted rainfall (maize meal) ==")
d = data.copy()
w = pd.read_csv(c.PROC / "rain_monthly_weighted.csv", parse_dates=["month"], index_col="month")["rain_mm"]
print("correlation:", round(w.corr(d["rain_mm"]), 3))
show("simple average", c.evaluate(d, "maize_meal", c.make_xgb, "XGBoost")[["h", "+rain", "all"]])
d["rain_mm"] = w
d = c.add_rain_anomaly(d)
show("area-weighted", c.evaluate(d, "maize_meal", c.make_xgb, "XGBoost")[["h", "+rain", "all"]])

# D. months after the 2025 gap
print("== D. After the 2025 gap (Aug 2025 - Sep 2026) ==")
post = {"post-gap": ("2025-08-01", "2026-09-01")}
for f in c.FOODS:
    both(data, f, post)

(c.RESULTS / "robustness_results.txt").write_text("\n".join(log))
