# Raw data (not included)

Download the files below and place them in this folder. Record the date you download each one in `DATA_LOG.md`.

| File (expected name) | Source | Used by |
|---|---|---|
| `FEWS_NET_Staple_Food_Price_Data.csv` | FEWS NET, Kenya staple food price data (Nairobi retail prices and fuel) | `scripts/01_clean_prices.py` |
| `cbk_daily_usd_2005_2024.csv` | Central Bank of Kenya, forex rates page, US dollar daily rates 3 Jan 2005 to 4 Jan 2024 (4,768 rows; originally downloaded as "Daily KES Exchange Rates (1).csv") | `scripts/02_build_exchange_rate.py` |
| `cbk_daily_usd_2024_2026.csv` | Central Bank of Kenya, US dollar daily rates 5 Jan 2024 to 3 Dec 2026 (728 rows; originally "TRADE WEIGHTED AVERAGE INDICATIVE RATES (1).csv"). Do not use the 25-row all-currency snapshot with a similar name | `scripts/02_build_exchange_rate.py` |
| `ken-rainfall-subnat-full.csv` | WFP / Climate Hazards Center, "Kenya: Rainfall Indicators at Subnational Level" (CHIRPS), via the Humanitarian Data Exchange | `scripts/03_build_rainfall.py` |

Check the licence terms of each source before redistributing any data.
The rainfall file should have 133,893 rows (8 level-1 and 73 level-2 areas); a smaller file is an incomplete download.
