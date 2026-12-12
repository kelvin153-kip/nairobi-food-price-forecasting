# Forecasting Nairobi Staple Food Prices

Can the price of maize meal, bread, vegetable oil or milk in Nairobi be forecast one to three months ahead, and do fuel prices, the exchange rate and rainfall help?
This project compares simple baselines, classical time series models and boosted-tree models on 261 months of retail prices (January 2005 to September 2026).

**Main finding: none of the models beat the naive forecast ("next month's price equals this month's") for any of the four foods.**
Monthly price changes behave close to a random walk (for maize meal no autocorrelation at lags 1 to 12 exceeded the noise bound; a few lags for the other foods did, as expected by chance and, for vegetable oil, because of one flagged value). Rainfall and fuel features helped boosted models for maize meal at 2 to 3 months in 2019-2024, but that gain was weak, shrank under a second library and under a robustness check, and did not hold after the 2025 data gap. The exchange rate added essentially nothing.

## Data (not included, see `data/raw/README.md`)
| Data | Source |
|---|---|
| Nairobi retail prices (maize meal 2 kg, bread 500 g, vegetable oil per litre, milk 500 ml), diesel and gasoline | FEWS NET Kenya staple food price data |
| USD/KES daily indicative rates, averaged by month | Central Bank of Kenya |
| Rainfall: ten-day CHIRPS totals for Trans Nzoia, Uasin Gishu and Nakuru, summed to months and averaged | WFP / Climate Hazards Center via the Humanitarian Data Exchange |

Cleaning decisions (gaps, removed rows, flagged outliers) are listed in [`DATA_LOG.md`](DATA_LOG.md).

## Method
- **Test design:** three 24-month windows (2019-20, 2021-22, 2023-24). For each window, models train only on data fully known before it; results are averaged over the windows. The 2025 gap (Jan to Jul) is avoided.
- **Metric:** MAPE (mean absolute percentage error), lower is better. Boosted models are averaged over 3 seeds.
- **Models:** naive; a rainfall rule of thumb; ARIMA(1,1,0); SARIMA(1,1,0)(1,0,0,12); Prophet; XGBoost and LightGBM predicting the log price change, each with four feature sets (price only, +fuel, +rain, all).
- **No leakage:** features use only information known at the forecast date; the rainfall anomaly compares each month with earlier years only. Model settings were fixed in advance, not tuned on the test windows.

## Results (average MAPE %, 1 / 2 / 3 months)
| Food | Naive | Rainfall rule | ARIMA | Best XGBoost |
|---|---|---|---|---|
| Maize meal | **5.4 / 7.7 / 9.8** | 5.6 / 7.9 / 10.1 | 5.6 / 7.8 / 9.9 | 6.5 / 8.4 / 10.2 |
| Bread | **2.6 / 3.4 / 4.0** | 2.8 / 3.7 / 4.3 | 2.6 / 3.4 / 4.0 | 3.2 / 4.0 / 4.7 |
| Vegetable oil | **3.6 / 4.7 / 5.6** | 4.1 / 5.7 / 6.9 | 3.7 / 4.8 / 5.7 | 4.7 / 6.0 / 7.5 |
| Milk | **3.8 / 5.0 / 5.4** | 4.0 / 5.2 / 5.6 | 3.8 / 5.0 / 5.3 | 4.2 / 5.4 / 5.6 |

**Full report:** [`docs/Final_Report.pdf`](docs/Final_Report.pdf) (also `.docx` and `.md`). Full tables, robustness checks and caveats: [`results/RESULTS.md`](results/RESULTS.md). The eight report figures are in `figures/`.

## Verification
The scripts were run on the original downloaded files and reproduce the saved outputs exactly: cleaned prices (difference 0), monthly exchange rate (0), monthly rainfall and the merged table (below 1e-13), and every table in `results/RESULTS.md` (checked cell by cell against steps 5 to 7).

## Limitations
Only three test windows; one market (Nairobi); one rainfall definition (three counties, identified from codes and area sizes and still to be verified against a boundaries file); untuned models; stepwise price series (bread, oil) that favour the naive forecast; two flagged values (oil July 2024, maize meal January 2024) that were tested for influence but not confirmed as errors. Results describe predictive value, not causal effects.

## Run it
```bash
pip install -r requirements.txt
# download the raw files into data/raw/ (see data/raw/README.md)
bash scripts/run_all.sh
```
Scripts run in order: `01_clean_prices` → `02_build_exchange_rate` → `03_build_rainfall` → `04_merge` → `05_models` → `06_classical_models` → `07_robustness` → `08_make_figures`. Each script checks its own output (shapes, known values) and stops with an error if something differs from the original analysis.

## Contents
`src/common.py` shared functions · `scripts/` pipeline · `results/` tables · `figures/` charts · `dashboard/nairobi_price_outlook.html` price outlook prototype (static data to September 2026) · `docs/Final_Report.*` final report · `docs/Project_Proposal.docx` project proposal · `notebooks/` the original Colab notebooks.

**Author:** Kelvin Kipkoech, BSc Data Science and Analytics, Jomo Kenyatta University of Agriculture and Technology.
