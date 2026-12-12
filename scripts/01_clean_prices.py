"""Step 1. Clean the FEWS NET Nairobi price file into one monthly table.

Input : data/raw/FEWS_NET_Staple_Food_Price_Data.csv
Output: data/processed/nairobi_monthly_clean.csv   (261 months x 6 series)
        data/processed/nairobi_filled_flags.csv    (which cells were filled by interpolation)
Rules : retail prices only; one row per month; gaps of <= 2 months are filled by linear interpolation;
        longer gaps (e.g. Jan-Jul 2025) are left empty.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RAW, PROC

NAMES = {"Maize Meal": "maize_meal", "Bread": "bread", "Refined Vegetable Oil": "veg_oil",
         "Cow's Milk (Fresh, Pasteurized)": "milk", "Diesel": "diesel", "Gasoline": "gasoline"}


def fill_short_gaps(s, max_gap=2):
    """Fill a gap only if the WHOLE gap is <= max_gap months (pandas' limit= would half-fill long gaps)."""
    is_na = s.isna()
    run_id = (is_na != is_na.shift()).cumsum()
    run_len = is_na.groupby(run_id).transform("sum")
    interp = s.interpolate(method="linear", limit_area="inside")
    out = s.copy()
    mask = is_na & (run_len <= max_gap)
    out[mask] = interp[mask]
    return out


raw = pd.read_csv(RAW / "FEWS_NET_Staple_Food_Price_Data.csv", encoding="utf-8-sig")
raw["month"] = pd.to_datetime(raw["period_date"]).dt.to_period("M").dt.to_timestamp()
raw = raw[raw["price_type"] == "Retail"]
assert not raw.duplicated(subset=["product", "month"]).any(), "duplicate product-month rows"

wide = raw.groupby(["month", "product"])["value"].mean().unstack().rename(columns=NAMES)
wide.columns.name = None
wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="MS"))
wide.index.name = "month"

clean = wide.apply(fill_short_gaps)
flags = wide.isna() & clean.notna()

PROC.mkdir(parents=True, exist_ok=True)
clean.to_csv(PROC / "nairobi_monthly_clean.csv")
flags.to_csv(PROC / "nairobi_filled_flags.csv")

print("shape:", clean.shape, "| missing per column:", clean.isna().sum().to_dict())
print("filled cells per column:", flags.sum().to_dict())
assert clean.shape == (261, 6), "expected 261 months x 6 series"
