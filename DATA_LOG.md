# Data log

## Sources
| Source | Content | Accessed |
|---|---|---|
| FEWS NET, Kenya staple food price data (https://fews.net/data/markets-and-trade | Nairobi retail prices, 2005 to Sep 2026 | 15 November 2026 |
| Central Bank of Kenya, forex rates page (file `cbk_daily_usd_2005_2024.csv`) | Daily USD rates, 3 Jan 2005 to 4 Jan 2024 | 3 Dec 2026 |
| Central Bank of Kenya, recent daily rates (file `cbk_daily_usd_2024_2026.csv`) | Daily USD rates, 5 Jan 2024 to 3 Dec 2026 | 3 Dec 2026 |
| WFP / CHC, "Kenya: Rainfall Indicators at Subnational Level" (CHIRPS v2), HDX | Ten-day rainfall by area, 1981 to 21 Nov 2026 | 4 Dec 2026|

## Cleaning decisions
**FEWS NET prices**
- Retail prices only; one value per product per month; 261 months (Jan 2005 to Sep 2026); maize meal starts Jan 2006.
- Gaps of one or two months filled by linear interpolation (5 values per series, 7 for maize meal; recorded in `nairobi_filled_flags.csv`): Nov 2014, Apr-May 2015, Apr 2022, Jun 2023, and for maize meal also May-Jun 2017.
- The seven-month gap Jan to Jul 2025 is left empty; no test window includes it.
- Long flat stretches (vegetable oil about 600 since late 2022; bread unchanged in about 65% of months) are kept as recorded.

**Exchange rate (20 daily rows removed after checking against neighbouring days)**
- 9 Mar 2012: two copies of 84.1483 removed (82.7514 fits the neighbours).
- 12 Apr 2015: all 17 rows (102.18) removed; a Sunday, about 10 shillings above both neighbours.
- 12 Nov 2015: 101.8771 removed (102.29 fits the neighbours).
- Four large moves (4 Dec 2007, 4 Jan 2008, 24 Jan 2008, 9 Apr 2008) were reviewed and kept as real volatility.
- Daily rates averaged by calendar month; the two files join with no overlap or gap (4 and 5 Jan 2024).

**Rainfall**
- Level-2 areas KE026137 (Trans Nzoia, 79 px), KE027143 (Uasin Gishu, 111 px), KE032168 (Nakuru, 238 px); names inferred from code numbering and area size, to be verified.
- Ten-day totals summed to months; counties averaged (simple average; area-weighted version kept for a robustness check, correlation 0.989).
- Data in the period is all marked `final`.

## Flagged values (not confirmed as errors; originals kept in the main results)
- Vegetable oil, July 2024: 339 between 600 and 600. Replacing it with 600 lowers every model's oil error by about 1.5 to 1.7 points and does not change the ranking.
- Maize meal, January 2024: 195 between 155 and 139. Replacing it with 147 lowers errors by up to 0.7 points and does not change the ranking.
