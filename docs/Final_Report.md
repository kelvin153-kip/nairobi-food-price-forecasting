---
title: "Forecasting Nairobi Staple Food Prices Using Time Series and Machine Learning Models, with Fuel Price, Exchange Rate and Rainfall Indicators"
author: "Kelvin Kipkoech"
date: "December 2026"
---

# Abstract

Food price volatility threatens household welfare in Kenya, yet ordinary buyers, traders and planners usually learn of price rises only after they happen. This study asked whether the monthly retail prices of four staples in Nairobi (maize meal, bread, vegetable oil and fresh milk) can be forecast one to three months ahead, and whether fuel prices, the USD/KES exchange rate and rainfall in maize-growing counties improve those forecasts. Using 261 monthly observations from January 2005 to September 2026 (FEWS NET, the Central Bank of Kenya and CHIRPS satellite rainfall), a naive forecast, a rainfall rule of thumb, ARIMA, SARIMA, Prophet, XGBoost and LightGBM were compared over three 24-month test windows, each trained only on earlier data. The naive forecast, which repeats the last observed price, was not beaten for any food at any horizon. ARIMA matched it within 0.2 points of error, the best boosted models trailed it by 0.2 to 1.9 points, and Prophet trailed it by far more. Fuel and rainfall features lowered boosted-model error for maize meal at two to three months by up to 1.7 points, but the gain was not consistent across foods, model libraries or periods; the exchange rate added essentially nothing; and in the months after a 2025 data gap the extra features made forecasts worse. Short-run changes in these prices are therefore close to unpredictable from the public information used here, and a last-price forecast with an honest range is the defensible benchmark. A dashboard prototype and a reproducible code repository accompany the report.

**Keywords:** food prices, forecasting, Kenya, maize meal, time series, gradient boosting

# Contents

1. Introduction
2. Related work and research gap
3. Data
4. Methods
5. Exploratory findings
6. Results
7. Discussion
8. Limitations
9. Conclusion
10. Practical use and reproducibility
11. References
12. Appendices

# 1. Introduction

## 1.1 Background

Staple foods such as maize products form the core of the Kenyan diet, and their prices strongly influence household budgets, food security and overall inflation. Food price volatility has been identified as a continuing concern for Kenya's economic development and stability (Ogol et al., 2025). Prices respond to many forces, including seasonal harvest cycles, rainfall that determines supply, the cost of transporting food to urban markets, and the value of the shilling against the dollar, which affects imported inputs and goods.

Nairobi is Kenya's largest urban market and depends heavily on food moved from other regions, which makes its prices sensitive to transport and currency conditions. Despite the availability of long public price series, such as those published by the Famine Early Warning Systems Network (FEWS NET) and the World Food Programme, price information is rarely turned into forward-looking forecasts that ordinary traders, farmers and planners can use.

## 1.2 Problem statement

Maize meal, bread, cooking oil and milk are basic staples, and sudden increases in their prices reduce the purchasing power of low-income households, squeeze small traders, and complicate planning by cooperatives and humanitarian agencies. Nairobi prices rose sharply in 2022 (maize meal went from KES 123 in January to KES 210 in July in the data used here), and such shocks are normally recognised only after they have happened. Existing work on Kenyan food prices often relies on aggregate indices or a single modelling approach, and it is not always clear whether additional drivers such as fuel prices, the exchange rate and rainfall improve forecasts once strong baselines are considered.

## 1.3 Objectives and research questions

The main objective was to develop and evaluate models that forecast the monthly retail prices of maize meal, bread, refined vegetable oil and fresh milk in Nairobi one to three months ahead, using historical prices and fuel price, exchange rate and rainfall indicators. The specific objectives were:

1. To collect, clean and integrate monthly data on Nairobi food prices, fuel prices, the KES/USD exchange rate and rainfall.
2. To build baseline, statistical and machine learning forecasting models for each of the four food prices.
3. To determine whether adding fuel price, exchange rate and rainfall features improves forecast accuracy for each food.
4. To evaluate the models using MAE, RMSE and MAPE on out-of-sample data at one, two and three-month horizons.
5. To develop an interactive dashboard that presents price forecasts.

The research questions were: (RQ1) Which forecasting model achieves the lowest error for each food at one to three months ahead? (RQ2) Does including fuel prices, the exchange rate and lagged rainfall improve accuracy compared with price-only models? (RQ3) How does accuracy change as the horizon increases, and how do the effects differ across the four foods?

The hypotheses were: H1, machine learning models using lagged prices and external indicators will have lower error than the naive baseline; H2, adding fuel and exchange rate features will reduce error compared with the price-only version of the same model; H3, forecast error will increase as the horizon lengthens.

## 1.4 Scope

The study covers the retail prices of four foods in Nairobi (maize meal, 2 kg pack; bread, 500 g; refined vegetable oil, per litre; fresh pasteurised milk, 500 ml) using monthly data for 2005 to 2026 and horizons of one to three months. It does not cover other markets, other food items or wholesale prices, and it measures predictive value, not causal effects.

# 2. Related work and research gap

Seasonal ARIMA models have been widely used for food price forecasting in sub-Saharan Africa, including Kenya (Ogol et al., 2025), where they have been applied to the food and beverage consumer price index (Wanjuki et al., 2021, as cited in Ogol et al., 2025). TBATS, a time series model that combines trend, seasonality and autocorrelation, was the most accurate method at horizons shorter than three months in a study of global maize prices (Zelingher & Makowski, 2022). These models are transparent and need little data, but they depend mainly on a series' own history. Prophet, an additive model designed for series with trend and seasonality, offers a practical alternative (Taylor & Letham, 2018).

Zelingher and Makowski (2022) compared six techniques for forecasting monthly global maize prices one to twelve months ahead and found that the tree-based machine learning methods (CART, random forest and gradient boosting) outperformed the linear models they tested, while TBATS was more accurate at horizons shorter than three months. In Kenya, Ogol et al. (2025) used World Food Programme price data to train XGBoost, gradient boosting, LightGBM, decision tree, random forest and linear regression models and proposed a hybrid of XGBoost and gradient boosting. Their models were evaluated with an 80/20 train-test split and 5-fold cross-validation on pooled data from many commodities, markets and price types, reporting R^2^ and errors on log prices, and a comparison with a naive last-price forecast was not reported in the sections reviewed. How well such models forecast one market's price into the future therefore remained open.

On the drivers, Dillon and Barrett (2016) used monthly maize and petrol prices from East African markets and found that global oil prices affect local maize prices mainly through transport costs, with an average elasticity of about 0.26. Sumba et al. (2024) found that the pass-through of shilling depreciation to Kenyan inflation is nonlinear, becoming significant only above a monthly depreciation threshold of 0.51%. Maize in Kenya is largely rain-fed, so rainfall affects harvests and, with a delay, market prices. Country briefs by the Food and Agriculture Organization of the United Nations (FAO) describe a south-western maize basket that includes Uasin Gishu, Trans Nzoia, Nakuru, Bungoma, Kericho and neighbouring counties, and link maize prices to seasonal rainfall, stocks, imports and fuel costs (FAO, 2023, 2026). The high maize prices of 2023 were attributed to reduced carryover stocks after below-average production in 2022, reduced imports from Uganda and high fuel prices (FAO, 2023). Nairobi is a consumption centre that relies largely on food grown elsewhere, so the rainfall that matters for its prices is that of the producing counties, not of Nairobi itself.

**Research gap.** Forecasting work in Kenya tends to use WFP or aggregate index data, while pass-through studies explain price movements instead of forecasting them. Few studies appear to combine a long local retail series for processed staples with fuel, exchange rate and lagged rainfall features, test each against strong baselines, and deliver a usable tool. This review is not exhaustive.

# 3. Data

## 3.1 Sources

*Table 1. Data sources.*

| Data | Source | Coverage | Accessed |
|:--------------|:------------------------|:-----------------|:-----------|
| Nairobi retail prices of maize meal, bread, vegetable oil, milk; diesel and gasoline | FEWS NET, Kenya staple food price data | Jan 2005 to Sep 2026 (maize meal from Jan 2006) | 15 Nov 2026 |
| USD/KES daily indicative rates | Central Bank of Kenya, two downloads | 3 Jan 2005 to 3 Dec 2026 | Dec 2026 (exact date to confirm) |
| Ten-day rainfall by area (CHIRPS v2) | WFP and Climate Hazards Center, via the Humanitarian Data Exchange | 1981 to 21 Nov 2026 | Late Nov to early Dec 2026 (exact date to confirm) |

## 3.2 Variables

The analysis table has 261 monthly rows (January 2005 to September 2026) and eight columns: four food prices (KES), diesel and gasoline (KES per litre), the monthly mean USD/KES rate, and monthly rainfall (mm). The FEWS NET file held 1,488 retail price records for six products. Rainfall was taken from three level-2 areas (Trans Nzoia, Uasin Gishu and Nakuru), identified from the code numbering of the rainfall file and the area sizes implied by the pixel counts (79, 111 and 238), so the names should be confirmed against an administrative boundaries lookup. The ten-day totals were summed to monthly totals, and the three counties were averaged. Figure 1 shows the four price series.

![Figure 1. Nairobi retail prices, January 2005 to September 2026. The shaded band marks the January to July 2025 gap.](../figures/fig1_price_history.png){width=100%}

## 3.3 Data quality

**Missing months.** Eleven months are absent from the FEWS NET file for every series: April and May 2015, April 2022, June 2023 and January to July 2025. A further blank price exists for November 2014 (all products) and for May and June 2017 (maize meal only). Gaps of one or two months were filled by linear interpolation (5 values per series, 7 for maize meal; recorded in a flag file). The seven-month gap in 2025 was left empty, and no test window includes it.

**Flat stretches.** Prices change little in some series: bread was unchanged from the previous month in 65% of months, vegetable oil and milk in about 48%, and maize meal in 19%. Vegetable oil stayed at about KES 600 per litre from late 2022. The standard deviation of the monthly percentage change was 4.0% for bread, 6.8% for milk, 7.6% for vegetable oil and 8.0% for maize meal.

**Exchange rate.** The two Central Bank files (4,768 and 728 daily rows) join without gap or overlap (4 and 5 January 2024). Conflicting or invalid daily rows were examined against neighbouring days: two copies of 84.1483 on 9 March 2012 and one rate of 101.8771 on 12 November 2015 did not fit their neighbours, and all 17 rows dated Sunday 12 April 2015 (about 10 shillings above both neighbours) were invalid. Twenty rows were removed in total. Four large moves in 2007 and 2008 were reviewed and kept as real volatility.

**Flagged values.** Two single values looked suspicious: vegetable oil in July 2024 (339, between months at 600) and maize meal in January 2024 (195, between 155 and 139). They could not be confirmed as errors from the file, so the originals were kept in the main results and the effect of replacing them was tested separately (Section 6.6).

# 4. Methods

## 4.1 Design

The work followed the CRISP-DM process (Chapman et al., 2000) from data understanding through preparation, modelling and evaluation to a deployment prototype. All steps are scripted in the accompanying repository.

## 4.2 Features and leakage control

For each forecast origin, the features were: log price changes over the previous 1, 3, 6 and 12 months; diesel and exchange rate changes over 1 and 3 months; the rainfall anomaly (rainfall minus the average of the same calendar month in earlier years only), with its 3 and 6-month averages; and the month of the year. Only information available at the forecast date was used. Four feature sets were compared: price only, price plus fuel, price plus rainfall, and all features.

## 4.3 Models

*Naive:* the forecast is the price h months earlier. *Rainfall rule of thumb:* the naive price multiplied by the average h-month change that followed dry spells (below-normal rainfall averaged over the last six months) or other periods in the training data. *ARIMA(1,1,0)* and *SARIMA(1,1,0)(1,0,0,12)* on log prices, with parameters estimated once on data before each window. *Prophet* with yearly seasonality, refitted at every forecast origin. *XGBoost* and *LightGBM* predicting the log price change (200 shallow trees, depth 2, learning rate 0.05, subsampling 0.8; LightGBM with 4 leaves and a minimum of 10 observations per leaf), converted back to a price. Prediction of changes was chosen because prices trend upward. Settings were fixed in advance and were not tuned on the test windows. Boosted-model results are averaged over three random seeds, whose variation was about 0.1 to 0.2 points.

## 4.4 Evaluation

Three 24-month test windows were used: 2019 to 2020, 2021 to 2022 and 2023 to 2024. For each window and horizon (1, 2 and 3 months), models were trained only on origins whose target month came before the window, and forecasts were made for every month in the window. Accuracy was measured by the mean absolute percentage error, MAPE = mean(|actual - forecast| / actual) x 100, averaged over the three windows. The windows avoid the 2025 gap, which would leave months with no actual price to score. A short additional check used the months after the gap (August 2025 to September 2026), where only 11 to 13 forecast and actual pairs per food were available.

## 4.5 Robustness checks

Four checks were run: replacing each flagged value, replacing the simple average of the three rainfall counties by an area-weighted average, comparing LightGBM with XGBoost, and the post-gap check.

# 5. Exploratory findings

**Levels versus changes.** The raw prices were strongly correlated with each other and with fuel and the exchange rate (0.77 to 0.84 for maize meal), but this reflects shared upward trends and is largely spurious. Rainfall, which has no trend, correlated at about 0.05 with every price. For monthly percentage changes the correlations were weak: the largest correlation of maize meal changes with any lagged driver (0 to 12 months) was about 0.17 in size, for rainfall anomaly at lag 1 (-0.17), the exchange rate at lag 0 (0.16) and diesel at lag 1 (0.16). A correlation of 0.17 corresponds to about 3% of the variation. The same rainfall correlations computed with a leakage-free anomaly differ by at most 0.03.

**Autocorrelation.** For maize meal, no autocorrelation of monthly changes at lags 1 to 12 exceeded the rough noise bound (about 0.13), and all were within about 0.12 (Figure 2). For the other foods a few lags did: bread at lags 1 (-0.19) and 12 (-0.21), milk at lag 4 (-0.18), and vegetable oil at lag 1 (-0.28). The oil value at lag 1 is produced by the single July 2024 value (a spike followed by a reversal); with that value replaced it falls to -0.10, inside the bound. With 48 autocorrelations examined, about two would be expected to exceed the bound by chance.

![Figure 2. Autocorrelation of monthly price changes. Dashed lines show a rough noise bound.](../figures/fig5_autocorrelation.png){width=100%}

**Seasonality of rainfall.** Rainfall in the three counties peaked in April and May (about 178 and 171 mm on average) and in August (158 mm), with the driest months from December to February (60, 34 and 45 mm; Figure 3).

![Figure 3. Average monthly rainfall in Trans Nzoia, Uasin Gishu and Nakuru.](../figures/fig6_rainfall_seasonality.png){width=80%}

# 6. Results

All figures in this section are average MAPE (%) over the three test windows, at 1, 2 and 3 months ahead. Lower is better.

## 6.1 The naive baseline and the other simple and classical models

*Table 2. All models by food (1 / 2 / 3 months).*

| Food | Naive | Rainfall rule | ARIMA(1,1,0) | SARIMA | Prophet |
|:--------|:-------------|:-------------|:-------------|:-------------|:--------------|
| Maize meal | **5.4 / 7.7 / 9.8** | 5.6 / 7.9 / 10.1 | 5.6 / 7.8 / 9.9 | 5.7 / 7.8 / 10.1 | 20.0 / 20.9 / 21.8 |
| Bread | **2.6 / 3.4 / 4.0** | 2.8 / 3.7 / 4.3 | **2.6 / 3.4 / 4.0** | 2.8 / 3.8 / 4.3 | 6.0 / 6.3 / 6.6 |
| Vegetable oil | **3.6 / 4.7 / 5.6** | 4.1 / 5.7 / 6.9 | 3.7 / 4.8 / 5.7 | 3.8 / 5.0 / 5.9 | 11.3 / 12.0 / 12.8 |
| Milk | **3.8 / 5.0 / 5.4** | 4.0 / 5.2 / 5.6 | 3.8 / 5.0 / 5.3 | 3.9 / 5.2 / 5.6 | 6.2 / 6.4 / 6.8 |

The naive forecast was the best or tied for best for every food and horizon. ARIMA matched it within 0.2 points (it was 0.1 better for milk at three months, which is a tie), and for bread it was identical, as the fitted model learned almost no pattern in the changes. SARIMA was slightly worse than both (0.1 to 0.4 points), consistent with no yearly pattern in price changes. Seasonal naive (the price a year earlier) and a three-month average, tried for maize meal, scored 26.6% and 7.3 / 9.4 / 11.3%. Error rose with the horizon in every model, for every food.

![Figure 4. Maize meal: models compared. Prophet (about 20 to 22%) is off the scale.](../figures/fig2_maize_meal_models.png){width=85%}

## 6.2 Boosted trees and the drivers

*Table 3. XGBoost and LightGBM by feature set (1 / 2 / 3 months).*

| Food | Model | Price only | + fuel | + rain | All |
|:-----|:------|:-----------|:-------|:-------|:----|
| Maize meal | XGBoost | 6.6 / 10.1 / 11.7 | 6.5 / 8.5 / 11.1 | 6.5 / 8.7 / 10.2 | 6.5 / 8.4 / 10.5 |
| Maize meal | LightGBM | 6.6 / 9.9 / 12.0 | 6.3 / 9.1 / 11.1 | 6.4 / 8.5 / 10.0 | 6.5 / 8.8 / 10.5 |
| Bread | XGBoost | 3.5 / 4.6 / 5.2 | 3.4 / 4.0 / 4.7 | 3.2 / 4.1 / 4.7 | 3.2 / 4.0 / 4.7 |
| Bread | LightGBM | 3.4 / 4.3 / 4.9 | 3.3 / 4.2 / 4.9 | 3.2 / 4.2 / 4.8 | 3.2 / 4.2 / 4.8 |
| Vegetable oil | XGBoost | 5.1 / 6.6 / 8.2 | 5.0 / 6.3 / 8.2 | 4.8 / 6.5 / 8.0 | 4.7 / 6.0 / 7.5 |
| Vegetable oil | LightGBM | 4.8 / 6.3 / 8.0 | 4.8 / 6.2 / 8.1 | 4.7 / 6.3 / 8.0 | 4.6 / 6.4 / 7.7 |
| Milk | XGBoost | 4.2 / 5.4 / 5.6 | 4.4 / 5.6 / 5.6 | 4.6 / 5.7 / 6.4 | 4.6 / 6.4 / 7.3 |
| Milk | LightGBM | 4.4 / 5.5 / 5.6 | 4.4 / 5.8 / 5.6 | 4.7 / 5.8 / 6.2 | 4.8 / 6.3 / 7.3 |

No boosted model beat the naive forecast for any food. The best XGBoost feature set trailed naive by 0.4 to 1.1 points for maize meal, 0.6 to 0.7 for bread, 1.1 to 1.9 for vegetable oil and 0.2 to 0.4 for milk (Figure 5). LightGBM and XGBoost differed by at most 0.4 points in any cell except maize meal with fuel at two months (0.6), so the choice of library did not matter.

![Figure 5. Naive, rainfall rule and best XGBoost for each food.](../figures/fig3_four_foods.png){width=100%}

**Effect of the drivers.** Adding all drivers saved the following points of MAPE (1 / 2 / 3 months, XGBoost then LightGBM): maize meal 0.1 / 1.7 / 1.2 and 0.1 / 1.1 / 1.5; bread 0.3 / 0.6 / 0.5 and 0.2 / 0.1 / 0.1; vegetable oil 0.4 / 0.6 / 0.7 and 0.2 / -0.1 / 0.3; milk -0.4 / -1.0 / -1.7 and -0.4 / -0.8 / -1.7 (Figure 6). Only maize meal (a gain) and milk (a loss) were reproduced clearly across both libraries.

![Figure 6. Points of error saved by adding fuel, exchange rate and rainfall (XGBoost).](../figures/fig4_driver_effect.png){width=85%}

For maize meal, one driver at a time (XGBoost, 1 / 2 / 3 months): price only 6.6 / 10.1 / 11.7; with fuel 6.5 / 8.5 / 11.1; with the exchange rate 6.7 / 9.9 / 11.6; with rainfall 6.5 / 8.7 / 10.2; all 6.5 / 8.4 / 10.5; naive 5.4 / 7.7 / 9.8. Fuel helped most at two months and rainfall at three. The exchange rate gave gains of 0.2 points or less. These gains are measured against a price-only model that was itself worse than naive.

## 6.3 The rainfall rule of thumb

In the training data before the 2023 to 2024 window, three-month maize meal price changes averaged about +4% after dry spells and about 0% otherwise, matching the popular expectation that drought raises prices. As a forecast the rule still trailed naive in all twelve combinations, by 0.2 to 0.3 points for maize meal, bread and milk and by 0.5 to 1.3 points for vegetable oil, although it was equal to or better than the best boosted model for every food. The direction of the effect is plausible, but its size and timing were not predictable enough to improve on assuming no change. A diagnostic that shrank the boosted model's predicted change towards zero (by a factor of 0.25 to 0.5) gave maize meal errors about 0.2 to 0.3 points below naive at two to three months, but the factor was chosen by looking at the test windows, so this is optimistic and is not counted as a win.

## 6.4 Robustness

*Table 4. Effect of the two flagged values on average error (1 / 2 / 3 months).*

| Check | Naive | XGBoost, all features |
|:--------------|:----------------|:----------------|
| Vegetable oil, as recorded (339) | 3.6 / 4.7 / 5.6 | 4.7 / 6.0 / 7.5 |
| Vegetable oil, replaced by 600 | 1.9 / 3.0 / 3.9 | 3.0 / 4.4 / 6.0 |
| Maize meal, as recorded (195) | 5.4 / 7.7 / 9.8 | 6.5 / 8.4 / 10.5 |
| Maize meal, replaced by 147 | 4.7 / 7.4 / 9.6 | 6.0 / 8.4 / 10.8 |

One value changed every model's vegetable oil error by 1.5 to 1.7 points, because a one-month spike spoils two forecasts: the month itself and the month that uses it as its starting point (Figure 7). The ranking did not change. For maize meal the effect was up to 0.7 points, and the closeness of the rainfall model to naive at three months weakened (0.4 points behind before, 0.9 after).

![Figure 7. Effect of replacing each flagged value on the naive forecast error.](../figures/fig7_flagged_values.png){width=100%}

**Weighting rainfall by area.** The area-weighted and simple averages correlated at 0.989. For maize meal, XGBoost with rainfall scored 6.3 / 8.4 / 10.4 (weighted) against 6.5 / 8.7 / 10.2 (simple), and with all features 6.4 / 8.3 / 10.7 against 6.5 / 8.4 / 10.5: differences of at most 0.3 points, with no consistent sign.

**After the 2025 gap.** For August 2025 to September 2026, naive again beat every model, by larger margins, and adding fuel and rainfall made boosted models worse (maize meal: naive 4.2 / 3.5 / 4.6; price only 5.0 / 4.1 / 5.6; with fuel 5.5 / 7.4 / 9.7; all 5.8 / 7.5 / 10.6). Naive errors for bread and vegetable oil were under 1%, as their prices barely moved. Diesel rose from about KES 163 in March 2026 to about KES 233 in May 2026, a range the models had not seen in training, which may explain why the fuel features hurt; this was not tested. Because only 11 to 13 forecasts per food were available, this is a warning, not proof, but it means the driver gains of 2019 to 2024 were not confirmed out of sample.

# 7. Discussion

**Why the naive forecast wins.** Monthly changes in these prices were nearly unrelated to earlier changes, particularly for maize meal, so the last price carried almost all of the usable information. A fitted model has to estimate patterns from about 200 noisy training months, and the variance it adds is larger than any signal it finds. The ordering of the results supports this: ARIMA, which has the fewest free parameters, came closest to naive; the rainfall rule, with two estimated numbers, came next; boosted trees, with many, were behind; and Prophet, which does not anchor to the latest price, was furthest. In a related finding, Zelingher and Makowski (2022) report that TBATS, which relies on the series' own dynamics, was best at horizons shorter than three months.

**Why Prophet fails.** Figure 8 shows maize meal in 2021 and 2022. When the price rose from about 120 to 210 shillings, Prophet's one-month-ahead forecast stayed far below it, at about 140 by the end of 2022, because its smooth trend adapts slowly to a level shift and it is not tied to the previous month's price. This is consistent with its error being almost the same at all horizons (a level error, not one that accumulates), and its penalty being largest for maize meal and vegetable oil, which had the biggest shifts. It is evidence for one window and one food, not a general proof.

![Figure 8. Maize meal, 2021 to 2022: actual price, naive forecast and Prophet forecast one month ahead.](../figures/fig8_prophet_vs_actual.png){width=90%}

**What the drivers do.** Rainfall and fuel carried some information for maize meal at two to three months: adding them reduced boosted-model error by up to 1.7 points, and the rainfall effect fits the idea that supply conditions act on prices with a delay. The evidence is weaker than it first appears. The gain was measured against a price-only model that was already worse than naive; it shrank for bread and vegetable oil when LightGBM replaced XGBoost; it weakened when the January 2024 maize meal value was replaced; and it reversed after the 2025 gap. The exchange rate showed no value as a forecasting feature, despite its same-month correlation with maize meal changes (0.16), which is in line with Ogol et al. (2025), who also report limited exchange rate impact. Milk behaved differently, with every added feature raising its error, which suggests that its price changes are unrelated to these drivers and the models fitted noise.

**Differences between foods.** Bread, vegetable oil and milk are partly stepwise: bread was unchanged in 65% of months, so "no change" is almost always close, and its naive error was lowest (2.6 to 4.0%). Maize meal moves most and has the largest errors (5.4 to 9.8%). The 2022 price rise and the large 2023 to 2024 fluctuations in maize meal put the most strain on every method.

**Practical meaning.** A user cannot expect any of the tested models to forecast the exact price of these staples better than the last price. What can be offered honestly is the last price with a range based on how far prices have moved over the same horizon in the past, and context such as a dry spell, which historically came before rises of about 3% over three months but did not make forecasts better. The dashboard prototype is built on that principle.

# 8. Limitations

- Only three 24-month test windows were used, so differences below about 0.5 points should be treated as unproven.
- The study covers one market (Nairobi), one rainfall definition (a simple average of three counties whose names were inferred from codes and area sizes) and one set of fixed, untuned model settings. Tuning on the test windows was avoided on purpose.
- Bread, vegetable oil and milk are partly stepwise, which favours the naive forecast.
- The two flagged values were not confirmed as errors; replacement values were chosen after looking at the data, so those checks are sensitivity analyses.
- The seven-month gap in 2025 prevented using the most recent period as a full test window; the post-gap check has 11 to 13 forecasts per food.
- Prophet and ARIMA used fixed settings and were not explored further; Prophet's explanation was examined only for maize meal in one window.
- A wider county basket, other markets, longer horizons and an LSTM model were not tested.
- Results describe predictive value, not causal effects.

# 9. Conclusion

## 9.1 Answers to the research questions

**RQ1.** The naive forecast had the lowest error for all four foods at all three horizons. ARIMA tied it, and every other model was worse.

**RQ2.** The evidence is mixed. Fuel and rainfall features lowered boosted-model error for maize meal at two to three months (by up to 1.7 points) and modestly for bread and vegetable oil, but the gains were not stable across libraries, a robustness check and the months after the 2025 gap. The exchange rate added essentially nothing, and all features made milk forecasts worse.

**RQ3.** Error grew with the horizon in every model and food (for naive maize meal, from 5.4% at one month to 9.8% at three). Foods differed in predictability: bread had the lowest error and maize meal the highest.

## 9.2 Hypotheses

*Table 5. Verdicts.*

| Hypothesis | Verdict |
|:--------------------------|:----------------------------------------|
| H1: Machine learning models beat the naive baseline | Not supported in any of the 12 food and horizon combinations |
| H2: Adding fuel and exchange rate features reduces error | Mixed: fuel helped maize meal at two months, the exchange rate did not, milk got worse |
| H3: Error increases as the horizon lengthens | Supported |

## 9.3 Deviations from the proposal

LSTM was not run. The Diebold-Mariano test was not run because no model beat the baseline, so there was no difference to test. The wider county basket was not tested, only an area-weighted version of the same three counties. ARIMA was run in addition to SARIMA. A rainfall rule of thumb was added as a baseline. The dashboard shows the last price, a historical range and context, and does not issue warnings of expected price increases, because the results did not support a reliable warning signal.

## 9.4 Future work

Estimating the probability of a large price rise (for example more than 10% in three months), which is a different question from forecasting the exact price and has not been tested; adding more producing counties and other markets; tuning model settings on validation data from before each window; testing longer horizons, where the gap between models and naive was narrowest; and verifying the two flagged values against another price source.

# 10. Practical use and reproducibility

**Dashboard.** A prototype page (`dashboard/nairobi_price_outlook.html`) lets the user choose a food and a horizon of one to three months. It shows the latest price (September 2026), a range equal to the middle 80% of past moves over the same horizon during the last 15 years, a price history chart, the average error of the no-change forecast in the 2019 to 2024 tests, and rainfall and diesel conditions. Its data are static and must be rebuilt when new prices arrive.

**Reproducibility.** The repository contains numbered scripts that rebuild every table and figure from the raw downloads. Each script checks its own output (shapes and known values) and stops with an error if the result differs from the original analysis. The scripts were run on the original files and reproduce the saved cleaned prices, exchange rate, rainfall and merged table exactly, and every table in this report. Raw data are not redistributed; `data/raw/README.md` lists what to download.

# 11. References

Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785-794). ACM. https://doi.org/10.1145/2939672.2939785

Dillon, B. M., & Barrett, C. B. (2016). Global oil prices and local food prices: Evidence from East Africa. *American Journal of Agricultural Economics, 98*(1), 154-171. https://doi.org/10.1093/ajae/aav040

Famine Early Warning Systems Network. (2026). *Kenya staple food price data* [Data set]. Retrieved November 15, 2026, from https://fews.net/data/markets-and-trade

Food and Agriculture Organization of the United Nations. (2023). *GIEWS country brief archive: Kenya* [PDF]. https://cb.apps.fao.org/country/KEN/pdf_archive/KEN_Archive.pdf

Food and Agriculture Organization of the United Nations. (2026). *GIEWS country brief: Kenya* (Reference date: 4 May 2026). https://www.fao.org/giews/countrybrief/country.jsp?code=KEN

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/

Ogol, B. O., Omondi, E., Olukuru, J., Muriithi, B., & Senagi, K. (2025). Predicting food prices in Kenya using machine learning: A hybrid model approach with XGBoost and gradient boosting. *Frontiers in Artificial Intelligence, 8*, Article 1661989. https://doi.org/10.3389/frai.2025.1661989

Sumba, J. O., Nyabuto, K. O., & Mugambi, P. J. (2024). Exchange rate and inflation dynamics in Kenya: Does the threshold level matter? *Heliyon, 10*(15), Article e35726. https://doi.org/10.1016/j.heliyon.2024.e35726

Taylor, S. J., & Letham, B. (2018). Forecasting at scale. *The American Statistician, 72*(1), 37-45.

Zelingher, R., & Makowski, D. (2022). Forecasting global maize prices from regional productions. *Frontiers in Sustainable Food Systems, 6*, Article 836437. https://doi.org/10.3389/fsufs.2022.836437

# 12. Appendices

## Appendix A. Data log summary

FEWS NET prices: retail only, one value per product per month, gaps of at most two months interpolated (5 values per series, 7 for maize meal), the 2025 gap left empty. Exchange rate: 20 daily rows removed (9 March 2012, 12 April 2015, 12 November 2015), four 2007 and 2008 moves kept, daily rates averaged by month. Rainfall: ten-day totals summed to months, three counties averaged, all data marked final. The full log is `DATA_LOG.md`.

## Appendix B. Features

Log price change over 1, 3, 6 and 12 months (`ret1`, `ret3`, `ret6`, `ret12`); month of year; diesel change over 1 and 3 months; USD/KES change over 1 and 3 months; rainfall anomaly (relative to earlier years only) and its 3 and 6-month averages. Feature sets: price only (`ret1` to `ret12`, month), plus fuel, plus rainfall, all.

## Appendix C. How to reproduce

Place the raw files in `data/raw/`, install `requirements.txt`, then run `scripts/run_all.sh` (steps 1 to 7) and `scripts/08_make_figures.py`. Full result tables are in `results/RESULTS.md`, and the original notebooks are in `notebooks/`.
