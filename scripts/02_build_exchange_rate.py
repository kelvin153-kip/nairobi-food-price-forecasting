"""Step 2. Build the monthly USD/KES exchange rate from the two CBK daily files.

Inputs : data/raw/cbk_daily_usd_2005_2024.csv  (columns Date, Currency, Mean, Buy, Sell; 3 Jan 2005 to 4 Jan 2024; 4,768 rows)
         data/raw/cbk_daily_usd_2024_2026.csv  (columns Date, Currency, EXCHANGE RATE; 5 Jan 2024 to 3 Dec 2026; 728 rows)
         (the original downloads were named "Daily KES Exchange Rates (1).csv" and "TRADE WEIGHTED AVERAGE INDICATIVE RATES (1).csv";
          rename them, or pass the two file names as command-line arguments)
Output : data/processed/usd_kes_monthly.csv  (261 months, Jan 2005 to Sep 2026)

Cleaning decisions (see DATA_LOG.md): three groups of conflicting or invalid daily rows were removed after
checking each against the neighbouring days (20 rows in total).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RAW, PROC

first = RAW / (sys.argv[1] if len(sys.argv) > 1 else "cbk_daily_usd_2005_2024.csv")
second = RAW / (sys.argv[2] if len(sys.argv) > 2 else "cbk_daily_usd_2024_2026.csv")

fx1 = pd.read_csv(first)
fx2 = pd.read_csv(second, encoding="utf-8-sig")
fx1["Date"] = pd.to_datetime(fx1["Date"], dayfirst=True)
fx2["Date"] = pd.to_datetime(fx2["Date"], dayfirst=True)

a = fx1[["Date", "Mean"]].copy()
a["Mean"] = a["Mean"].round(4)
bad = (((a["Date"] == "2012-03-09") & (a["Mean"] == 84.1483))    # 82.75 fits the neighbours; 84.15 does not
       | (a["Date"] == "2015-04-12")                              # a Sunday, about 10 shillings above both neighbours
       | ((a["Date"] == "2015-11-12") & (a["Mean"] == 101.8771)))  # 102.29 fits the neighbours; 101.88 does not
print("rows removed:", int(bad.sum()), "(expected 20)")
a = a[~bad].rename(columns={"Mean": "usd_kes"})
b = fx2[["Date", "EXCHANGE RATE"]].rename(columns={"EXCHANGE RATE": "usd_kes"})

fx = pd.concat([a, b]).sort_values("Date").drop_duplicates(subset="Date").reset_index(drop=True)
assert fx["Date"].is_unique
print("daily rows:", len(fx), "(expected 5465)")

monthly = fx.set_index("Date")["usd_kes"].resample("MS").mean().loc["2005-01-01":"2026-09-01"].rename("usd_kes")
monthly.index.name = "month"
assert monthly.shape == (261,), monthly.shape

# Known values from the original analysis, as a reproducibility check
known = {"2005-01-01": 77.925133, "2005-02-01": 76.938105, "2012-03-01": 82.896686,
         "2015-04-01": 93.437765, "2026-09-01": 129.540455}
for k, v in known.items():
    assert abs(monthly.loc[k] - v) < 1e-3, f"{k}: {monthly.loc[k]} != {v}"
print("matches the original analysis at", len(known), "check months")

PROC.mkdir(parents=True, exist_ok=True)
monthly.to_csv(PROC / "usd_kes_monthly.csv")
