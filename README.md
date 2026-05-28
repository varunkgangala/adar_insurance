# Insurance Premium Predictor (AdaBoost Regressor)

An end-to-end Machine Learning web application built with **Streamlit** and **Scikit-Learn** to predict medical insurance premium costs (`charges`) using patient demographic and health habits data. 

Originally built as a Random Forest Classifier to predict smoker status, this repository has been comprehensively refactored into a continuous **AdaBoost Regressor** pipeline to predict precise monetary coverage fees.

---

## 📊 Dataset Overview
The application utilizes the classic `insurance.csv` dataset, which maps medical costs billed by health insurance to individual patient features:
* **Target Feature:** `charges` (Continuous numerical float value)
* **Input Features:** `age`, `bmi`, `children` (numerical), and `sex`, `smoker`, `region` (categorical).

---

## 🛠️ Architecture & Preprocessing
Because Scikit-Learn's `AdaBoostRegressor` relies on sequential base estimators (Decision Tree stumps) that require entirely numeric data matrix inputs, an automated `ColumnTransformer` preprocessing architecture is integrated:
* **Numerical Features:** Scaled using a `StandardScaler` to optimize variance alignment.
* **Categorical Features:** Multi-class and binary values (`sex`, `smoker`, `region`) are encoded via `OneHotEncoder(drop='first')` to cleanly drop redundant features and avoid multi-collinearity.

---

## 📂 Project Directory Structure

```text
adac_insurance/
│
├── data/
│   └── insurance.csv          # Raw data file
│
├── models/
│   └── model.pkl              # Serialized trained Scikit-Learn AdaBoost Pipeline
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py  # Data extraction, pipeline creation & transformations
│   ├── prediction.py          # Isolated production inference function
│   └── visualization.py       # Matplotlib & Seaborn dashboard graphing engines
│
├── app.py                     # Streamlit multi-page UI web application
├── train_model.py             # Pipeline builder, model fitting, and export tool
├── evaluate.py                # Command-line testing script (R², MAE, RMSE metrics)
└── requirements.txt           # Verified package environment dependencies