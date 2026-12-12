"""Step 3. Build the monthly rainfall series for the maize-growing counties.

Input : data/raw/ken-rainfall-subnat-full.csv   (WFP / CHC, CHIRPS; ten-day totals; 133,893 rows)
Output: data/processed/rain_monthly.csv         (261 months; simple average of three counties)
        data/processed/rain_monthly_weighted.csv (area-weighted version, used as a robustness check)
Counties (admin level 2; identified from the code numbering and the pixel counts, i.e. area):
        KE026137 Trans Nzoia (79 px), KE027143 Uasin Gishu (111 px), KE032168 Nakuru (238 px).
        Verify the names against an administrative boundaries lookup.
Ten-day values are SUMMED to a month; counties are AVERAGED (sum over time, average over space).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RAW, PROC

COUNTIES = {"KE026137": ("trans_nzoia", 79), "KE027143": ("uasin_gishu", 111), "KE032168": ("nakuru", 238)}

rain = pd.read_csv(RAW / "ken-rainfall-subnat-full.csv")
assert rain.shape == (133893, 15), f"incomplete download? shape {rain.shape}"
rain["date"] = pd.to_datetime(rain["date"])

r = rain[(rain["adm_level"] == 2) & rain["PCODE"].isin(COUNTIES)]
r = r[(r["date"] >= "2005-01-01") & (r["date"] <= "2026-09-30")].copy()
assert set(r["version"]) == {"final"}, "preliminary data in the period"
r["month"] = r["date"].dt.to_period("M").dt.to_timestamp()
assert (r.groupby(["PCODE", "month"]).size() == 3).all(), "every month needs exactly three ten-day values"

by = r.groupby(["month", "PCODE"])["rfh"].sum().unstack()
simple = by.mean(axis=1).rename("rain_mm")
weights = {k: v[1] for k, v in COUNTIES.items()}
weighted = (sum(by[k] * w for k, w in weights.items()) / sum(weights.values())).rename("rain_mm")
assert simple.shape == (261,) and abs(simple.iloc[0] - 43.9729) < 0.01, simple.iloc[0]

PROC.mkdir(parents=True, exist_ok=True)
simple.to_csv(PROC / "rain_monthly.csv")
weighted.to_csv(PROC / "rain_monthly_weighted.csv")
print("simple vs weighted correlation:", round(simple.corr(weighted), 3))
print(simple.describe().round(1).to_dict())
