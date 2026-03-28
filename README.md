# Spatiotemporal PM₂.₅ Forecasting from Aral Sea Dust

**Physics-Guided CNN–BiLSTM–MHA Model**  
3-day ahead Health Risk Index forecasts over Central Asia (Kazakhstan, Uzbekistan, Turkmenistan)

## Overview

This project implements a **physics-guided spatiotemporal deep learning model** for forecasting fine particulate matter (PM₂.₅) originating from the Aralkum Desert (dried Aral Sea). The model fuses multi-source reanalysis data (MERRA-2, ERA5, CAMS, Soil Water Index) and uses spatial + temporal attention to capture dust emission and transport dynamics.

**Key Highlights:**

- Achieves **R² = 0.676** (Day +1) and **R² = 0.341** (Day +3) on 2021 test set
- Outperforms Transformer baseline with **13% fewer parameters**
- Zero misclassifications between **Good** and **Hazardous** AQI categories across all lead times
- Strong improvement over persistence baseline (ΔR² up to **+0.526** at Day +3)
- Full anti-overfitting design (train-only normalization, reduced capacity, recurrent dropout)

## Repository Contents

- `model.py` — Complete training & inference pipeline (exactly as used in the research)
- `requirements.txt` — Required Python packages
- `datasets.txt` — Overview of all datasets and sources

## Results Summary

| Lead Time | R²    | RMSE   | MAE    |
| --------- | ----- | ------ | ------ |
| Day +1    | 0.676 | 0.6515 | 0.4575 |
| Day +2    | 0.489 | 0.8177 | 0.5771 |
| Day +3    | 0.341 | 0.9283 | 0.6516 |

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python model.py
```
