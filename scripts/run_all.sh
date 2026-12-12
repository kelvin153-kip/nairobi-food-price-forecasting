#!/usr/bin/env bash
# Runs the whole pipeline from the raw files in data/raw/. Takes roughly 10-20 minutes (Prophet is the slowest).
set -e
python scripts/01_clean_prices.py
python scripts/02_build_exchange_rate.py
python scripts/03_build_rainfall.py
python scripts/04_merge.py
python scripts/05_models.py
python scripts/06_classical_models.py
python scripts/07_robustness.py
python scripts/08_make_figures.py
