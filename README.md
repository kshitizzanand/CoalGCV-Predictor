# Coal Calorific Value Prediction from Proximate Analysis using Machine Learning

Predicting Gross Calorific Value (GCV, as-received MJ/kg) of global coal samples from proximate analysis parameters (Moisture, Ash, Volatile Matter, Fixed Carbon) and engineered fuel ratios using the **USGS World Coal Quality Inventory (WoCQI)**.

---

## 1. Project Overview & Motivation
Laboratory bomb calorimetry for Gross Calorific Value (GCV) is time-consuming and costly compared to standard proximate analysis. Classical empirical equations (such as Goutal's formula) rely on fixed linear coefficients that degrade across diverse coal ranks and high-ash seams. This project builds a reproducible, leak-free supervised machine learning pipeline to predict GCV from proximate parameters and domain-engineered ratios.

## 2. Dataset & Cleaning Pipeline
* **Source:** U.S. Geological Survey (USGS) World Coal Quality Inventory — *Open-File Report 2010-1196* (`WoCQI_v1_1.xls` + `WoCQI_ADD_v1.xls`, 1,843 raw rows across 57 countries).
* **Cleaning Rules (`src/preprocessing.py`):**
  1. Standardized USGS missing-value markers (`n.d.`, `<RPT`, `-`) and dropped records missing Moisture, Ash, Volatile Matter, Fixed Carbon, or GCV.
  2. Filtered out non-coal lithologies (`claystone parting`, `siderite parting`, `shale`, `siltstone`, `limestone`).
  3. Enforced physical bounds and mass-balance conservation ($98\% \le \text{Moisture} + \text{Ash} + \text{VM} + \text{FC} \le 102\%$).
  4. **Final Clean Dataset:** **1,136 coal samples** (`590` bituminous, `162` subbituminous, `132` anthracite, `121` lignite, `131` other/unknown).
* **Engineered Features:**
  * `fuel_ratio` = $\text{Fixed Carbon} / \text{Volatile Matter}$
  * `ash_moisture_ratio` = $\text{Ash} / (\text{Moisture} + 0.1)$
  * `vm_combustible` = $\frac{\text{Volatile Matter}}{\text{Volatile Matter} + \text{Fixed Carbon}} \times 100$

## 3. Model Performance (80/20 Stratified Hold-Out & 5-Fold Basin GroupKFold)

| Model | GroupKFold CV RMSE (MJ/kg) | Test RMSE (MJ/kg) | Test MAE (MJ/kg) | Test $R^2$ | Test MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Tuned)** | **1.0908** | **0.9931** | **0.7272** | **0.9751** | **4.13%** |
| XGBoost (Default) | 1.1061 | 1.0004 | 0.7291 | 0.9747 | 4.24% |
| LightGBM | 1.1958 | 1.0144 | 0.7343 | 0.9740 | 4.12% |
| Random Forest | 1.1649 | 1.0244 | 0.7378 | 0.9735 | 4.21% |
| Lasso Regression | 1.1826 | 1.2241 | 0.8353 | 0.9621 | 5.10% |
| OLS Linear Regression | 1.1842 | 1.2242 | 0.8304 | 0.9621 | 5.18% |
| Ridge Regression | 1.1809 | 1.2244 | 0.8310 | 0.9621 | 5.16% |
| Goutal Formula (Empirical) | — | 2.3540 | 1.8701 | 0.8599 | 11.22% |

### Hold-Out Error Breakdown by Coal Rank (XGBoost Tuned)

| Coal Rank | Test Samples | MAE (MJ/kg) | RMSE (MJ/kg) |
| :--- | :---: | :---: | :---: |
| Subbituminous | 33 | 0.5584 | 0.7083 |
| Bituminous | 118 | 0.6151 | 0.8235 |
| Anthracite | 27 | 0.7198 | 0.9813 |
| Unknown | 23 | 1.0063 | 1.3488 |
| Lignite | 24 | 1.1648 | 1.4528 |
| Other | 3 | 1.4236 | 1.8065 |

## 4. Key Visual Insights

### Predicted vs. Actual GCV & Residuals
![Predicted vs Actual](reports/figures/05_predicted_vs_actual_residuals.png)

### SHAP Feature Importance
![SHAP Summary](reports/figures/06_shap_summary.png)

## 5. Repository Structure
```text
CoalGCV-Predictor/
├── data/
│   ├── raw/                  # USGS WoCQI .xls files (excluded via .gitignore)
│   └── processed/            # Cleaned feature dataset
├── models/
│   └── best_gcv_model.joblib # Serialized tuned XGBoost artifact
├── notebooks/
│   └── 01_data_exploration.ipynb
├── reports/
│   ├── figures/              # High-resolution EDA, residual, and SHAP plots
│   ├── model_comparison.csv
│   └── error_by_rank.csv
├── src/
│   ├── data_loader.py        # Raw Excel ingestion and schema unification
│   ├── preprocessing.py      # Physical filtering and domain feature engineering
│   ├── models.py             # Stratified split, GroupKFold CV, tuning & persistence
│   └── evaluation.py         # Residual analysis, rank error metrics & SHAP plots
└── requirements.txt


 ## 6. How to Reproduce

 git clone [https://github.com/kshitizzanand/CoalGCV-Predictor.git](https://github.com/kshitizzanand/CoalGCV-Predictor.git)
cd CoalGCV-Predictor
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Place WoCQI_v1_1.xls and WoCQI_ADD_v1.xls inside data/raw/, then run:
python src/preprocessing.py
python src/models.py
python src/evaluation.py

7. Citation & Future Work

Data Citation: Tewalt, S.J., Belkin, H.E., SanFilipo, J.R., Merrill, M.D., Palmer, C.A., Warwick, P.D., Karlsen, A.W., Finkelman, R.B., and Park, A.J., comp., 2010, Chemical analyses in the World Coal Quality Inventory, version 1: U.S. Geological Survey Open-File Report 2010-1196.

Future Work: Incorporate ultimate analysis features ($C, H, N, S, O$), train a dedicated Indian coal transfer-learning subset, and deploy a Streamlit inference app.