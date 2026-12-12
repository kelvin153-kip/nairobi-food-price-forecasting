"""Step 5. Baselines and boosted-tree models for all four foods.

Evaluates, for 1-, 2- and 3-month horizons over three 24-month test windows (2019-20, 2021-22, 2023-24):
naive, rainfall rule of thumb, XGBoost and LightGBM with four feature sets (price only, +fuel, +rain, all).
Metric: average MAPE (%) across the three windows (boosted models also averaged over three seeds).
Output: results/model_results.csv
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as c

data = c.load_master()
parts = []
for food in c.FOODS:
    print("running", food)
    n = c.naive_scores(data, food).rename(columns={"naive": "MAPE"})
    r = c.rule_scores(data, food)
    boosted = []
    for label, maker in [("XGBoost", c.make_xgb), ("LightGBM", c.make_lgbm)]:
        e = c.evaluate(data, food, maker, label)
        boosted.append(e.melt(id_vars=["food", "model", "h"], var_name="features", value_name="MAPE"))
    n["features"], r["features"] = "-", "-"
    parts += [n, r] + boosted

res = pd.concat(parts, ignore_index=True)
c.RESULTS.mkdir(exist_ok=True)
res.to_csv(c.RESULTS / "model_results.csv", index=False)
table = res.pivot_table(index=["food", "model", "features"], columns="h", values="MAPE").round(1)
print(table.to_string())
