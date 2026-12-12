# Original Colab notebooks (provenance)

These are the notebooks the analysis was first run in, kept as they were, including repeated cells and saved outputs.
- `01_price_cleaning_colab.ipynb`: cleaning the FEWS NET prices (reproduced by `scripts/01_clean_prices.py`).
- `02_rainfall_merge_models_colab.ipynb`: rainfall, merging, exploration, baselines, boosted models, ARIMA/SARIMA/Prophet and the robustness checks (reproduced by scripts 03 to 07).

The notebook for the exchange rate cleaning was lost; `scripts/02_build_exchange_rate.py` rebuilds it and reproduces the saved monthly file exactly.
Note: the exploratory correlation cells in notebook 02 use a rainfall anomaly based on the whole period; the modelling cells use the past-years-only version.
