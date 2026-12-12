"""Step 4. Merge the three monthly tables into the master modelling table.

Output: data/processed/nairobi_model_data.csv  (261 months x 8 columns)
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import PROC

idx = dict(parse_dates=["month"], index_col="month")
food = pd.read_csv(PROC / "nairobi_monthly_clean.csv", **idx)
fx = pd.read_csv(PROC / "usd_kes_monthly.csv", **idx)
rain = pd.read_csv(PROC / "rain_monthly.csv", **idx)

for name, t in [("food", food), ("fx", fx), ("rain", rain)]:
    assert t.shape[0] == 261 and t.index.is_unique, name

data = food.join(fx, how="inner").join(rain, how="inner")
print(data.shape, data.isna().sum().to_dict())
assert data.shape == (261, 8)
assert data[["usd_kes", "rain_mm"]].isna().sum().sum() == 0
data.to_csv(PROC / "nairobi_model_data.csv")
