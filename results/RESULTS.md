# Results

Average MAPE (%) over three 24-month test windows (2019-20, 2021-22, 2023-24). Format: 1 / 2 / 3 months ahead. Lower is better; **bold** = lowest in the row. Boosted models averaged over three seeds. These values come from the analysis run in Colab; rerun `scripts/05_models.py` to `07_robustness.py` to regenerate them.

## 1. Four foods, all models
| Food | Naive | Rainfall rule | ARIMA(1,1,0) | SARIMA | Prophet |
|---|---|---|---|---|---|
| Maize meal | **5.4 / 7.7 / 9.8** | 5.6 / 7.9 / 10.1 | 5.6 / 7.8 / 9.9 | 5.7 / 7.8 / 10.1 | 20.0 / 20.9 / 21.8 |
| Bread | **2.6 / 3.4 / 4.0** | 2.8 / 3.7 / 4.3 | **2.6 / 3.4 / 4.0** | 2.8 / 3.8 / 4.3 | 6.0 / 6.3 / 6.6 |
| Vegetable oil | **3.6 / 4.7 / 5.6** | 4.1 / 5.7 / 6.9 | 3.7 / 4.8 / 5.7 | 3.8 / 5.0 / 5.9 | 11.3 / 12.0 / 12.8 |
| Milk | **3.8 / 5.0 / 5.4** | 4.0 / 5.2 / 5.6 | 3.8 / 5.0 / 5.3 | 3.9 / 5.2 / 5.6 | 6.2 / 6.4 / 6.8 |

## 2. Boosted trees by feature set
| Food | Model | Price only | + fuel | + rain | All |
|---|---|---|---|---|---|
| Maize meal | XGBoost | 6.6 / 10.1 / 11.7 | 6.5 / 8.5 / 11.1 | 6.5 / 8.7 / 10.2 | 6.5 / 8.4 / 10.5 |
| Maize meal | LightGBM | 6.6 / 9.9 / 12.0 | 6.3 / 9.1 / 11.1 | 6.4 / 8.5 / 10.0 | 6.5 / 8.8 / 10.5 |
| Bread | XGBoost | 3.5 / 4.6 / 5.2 | 3.4 / 4.0 / 4.7 | 3.2 / 4.1 / 4.7 | 3.2 / 4.0 / 4.7 |
| Bread | LightGBM | 3.4 / 4.3 / 4.9 | 3.3 / 4.2 / 4.9 | 3.2 / 4.2 / 4.8 | 3.2 / 4.2 / 4.8 |
| Vegetable oil | XGBoost | 5.1 / 6.6 / 8.2 | 5.0 / 6.3 / 8.2 | 4.8 / 6.5 / 8.0 | 4.7 / 6.0 / 7.5 |
| Vegetable oil | LightGBM | 4.8 / 6.3 / 8.0 | 4.8 / 6.2 / 8.1 | 4.7 / 6.3 / 8.0 | 4.6 / 6.4 / 7.7 |
| Milk | XGBoost | 4.2 / 5.4 / 5.6 | 4.4 / 5.6 / 5.6 | 4.6 / 5.7 / 6.4 | 4.6 / 6.4 / 7.3 |
| Milk | LightGBM | 4.4 / 5.5 / 5.6 | 4.4 / 5.8 / 5.6 | 4.7 / 5.8 / 6.2 | 4.8 / 6.3 / 7.3 |

Effect of adding all drivers (points of MAPE saved, XGBoost / LightGBM): maize meal 0.1, 1.7, 1.2 / 0.1, 1.1, 1.5; bread 0.3, 0.6, 0.5 / 0.2, 0.1, 0.1; vegetable oil 0.4, 0.6, 0.7 / 0.2, -0.1, 0.3; milk -0.4, -1.0, -1.7 / -0.4, -0.8, -1.7. Only maize meal (gain) and milk (loss) reproduce clearly across both libraries.

## 3. Maize meal, one driver at a time (XGBoost)
Price only 6.6 / 10.1 / 11.7; + fuel 6.5 / 8.5 / 11.1; + exchange rate 6.7 / 9.9 / 11.6; + rainfall 6.5 / 8.7 / 10.2; all 6.5 / 8.4 / 10.5; naive 5.4 / 7.7 / 9.8. The exchange rate gives gains of 0.2 or less.

## 4. Robustness checks
| Check | Naive | XGBoost (all features) |
|---|---|---|
| Vegetable oil, July 2024 as recorded (339) | 3.6 / 4.7 / 5.6 | 4.7 / 6.0 / 7.5 |
| Vegetable oil, July 2024 replaced by 600 | 1.9 / 3.0 / 3.9 | 3.0 / 4.4 / 6.0 |
| Maize meal, January 2024 as recorded (195) | 5.4 / 7.7 / 9.8 | 6.5 / 8.4 / 10.5 |
| Maize meal, January 2024 replaced by 147 | 4.7 / 7.4 / 9.6 | 6.0 / 8.4 / 10.8 |
| Maize meal, area-weighted rainfall (XGBoost +rain / all) | | 6.3 / 8.4 / 10.4 and 6.4 / 8.3 / 10.7 (simple average: 6.5 / 8.7 / 10.2 and 6.5 / 8.4 / 10.5) |

The ranking never changes; naive stays best. Replacing the oil value lowers every model's oil error by about 1.5 to 1.7 points; area weighting changes maize meal results by at most 0.3 points with no consistent sign.

## 5. After the 2025 gap (Aug 2025 to Sep 2026; 11 to 13 forecasts per food, a small sample)
| Food | Naive | XGBoost price only | + fuel | + rain | All |
|---|---|---|---|---|---|
| Maize meal | 4.2 / 3.5 / 4.6 | 5.0 / 4.1 / 5.6 | 5.5 / 7.4 / 9.7 | 6.0 / 5.8 / 6.7 | 5.8 / 7.5 / 10.6 |
| Bread | 0.3 / 0.7 / 0.8 | 0.9 / 1.3 / 1.3 | 1.4 / 2.1 / 2.3 | 1.2 / 1.2 / 2.1 | 1.2 / 1.5 / 2.0 |
| Vegetable oil | 0.7 / 0.7 / 0.8 | 1.5 / 2.0 / 2.2 | 2.1 / 2.6 / 5.2 | 2.4 / 2.3 / 2.7 | 1.7 / 2.2 / 5.2 |
| Milk | 3.5 / 3.9 / 3.7 | 4.0 / 5.2 / 5.5 | 4.8 / 5.9 / 6.0 | 4.4 / 6.3 / 6.3 | 4.5 / 5.9 / 5.8 |

Naive again wins, and adding fuel and rainfall made the boosted models worse in this period, so the 2019-2024 driver gains were not confirmed out of sample. A possible reason (untested) is that diesel rose to levels outside the training range, which tree models cannot extrapolate to.

## 6. Exploratory evidence
Note: the exploratory rainfall anomaly in the Colab notebook used a whole-period climatology (includes future years). Recomputed with the past-years-only anomaly, the lag correlations change by at most 0.03 at the lags that matter (lag 0: -0.14 and -0.14; lag 1: -0.17 and -0.16; lag 2: -0.10 and -0.11), so the conclusion is unchanged.

Correlations of raw prices are high (0.77 to 0.84) only because all series trend upward. For monthly changes, the largest lagged correlation with maize meal was about 0.17 in size (so about 3% of variance), and its own-past autocorrelations were all within ±0.12. For the other foods a few lags exceeded the rough noise bound (about 0.13): bread at lags 1 (-0.19) and 12 (-0.21), milk at lag 4 (-0.18), and vegetable oil at lag 1 (-0.28, which falls to -0.10 once the July 2024 value is replaced). About two of the 48 coefficients would exceed the bound by chance.
