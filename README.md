# Water Quality & Potability Prediction (VOIS AICTE Major Project)

An end-to-end supervised machine learning project that predicts drinking water potability from 9 physicochemical parameters using leak-free preprocessing pipelines, statistical hypothesis testing, and hyperparameter-tuned ensemble models.

---

## Project Overview

Access to safe drinking water is critical for public health. This project evaluates physicochemical water quality measurements to classify whether a water sample is **Potable (`1`)** or **Non-Potable (`0`)**, while prioritizing precision-safety trade-offs to minimize false-positive classifications.

### Key Highlights
- **Dataset Audit:** 3,276 samples across 9 continuous numeric predictors (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`) with zero duplicate rows.
- **Exploratory Data Analysis & Statistical Testing:** Class distribution analysis, missing value audit, KDE histograms, class-wise boxplots, Pearson correlation heatmap, and non-parametric **Mann-Whitney U tests**.
- **Leak-Free Preprocessing:** `ColumnTransformer` and `Pipeline` combining `SimpleImputer(strategy="median")` and `StandardScaler()` fitted strictly inside training splits/folds.
- **Model Benchmarking & Tuning:** 5-fold stratified cross-validation across 6 configurations (Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, and Random Forest + Domain Feature Engineering), followed by `GridSearchCV` optimizing for **F1-Score**.
- **Model Persistence:** Serialized final scikit-learn pipeline saved via `joblib` for inference.

---

## Repository Structure

```text
VOIS-AICTE-Water-Quality-Potability/
├── data/
│   └── water_potability.csv                         # Water quality dataset (3,276 samples)
├── notebooks/
│   └── VOIS_AICTE_Water_Quality_Potability.ipynb    # Full EDA, modeling, tuning & evaluation notebook
├── models/
│   └── water_potability_rf_pipeline.joblib          # Serialized best Random Forest pipeline
├── .gitignore                                       # Ignored system, cache, and environment files
├── LICENSE                                          # MIT License
├── README.md                                        # Project documentation
└── requirements.txt                                 # Python dependencies
```

---

## Dataset Summary

| Feature | Description | Missing Values |
| :--- | :--- | :--- |
| `ph` | pH value of water (0 to 14 scale) | ~14.99% (491) |
| `Hardness` | Capacity of water to precipitate soap (mg/L) | 0% |
| `Solids` | Total dissolved solids — TDS (ppm) | 0% |
| `Chloramines` | Amount of Chloramines (ppm) | 0% |
| `Sulfate` | Amount of Sulfates dissolved (mg/L) | ~23.84% (781) |
| `Conductivity` | Electrical conductivity of water (μS/cm) | 0% |
| `Organic_carbon` | Amount of organic carbon (ppm) | 0% |
| `Trihalomethanes` | Amount of Trihalomethanes (μg/L) | ~4.95% (162) |
| `Turbidity` | Measure of light-emitting property of water (NTU) | 0% |
| `Potability` | **Target:** `1` = Potable (39.01%), `0` = Non-Potable (60.99%) | 0% |

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/VOIS-AICTE-Water-Quality-Potability.git
cd VOIS-AICTE-Water-Quality-Potability
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Notebook
- **Locally:** Launch Jupyter Notebook or VS Code and open `notebooks/VOIS_AICTE_Water_Quality_Potability.ipynb`.
- **Google Colab:** Upload `notebooks/VOIS_AICTE_Water_Quality_Potability.ipynb` to Google Colab and ensure `water_potability.csv` is accessible in your Google Drive or local session storage.

---

## Domain Limitations & Safety Disclaimer

- **Dataset Constraints:** The dataset covers physicochemical parameters only and does not include microbiological contaminants (*E. coli*, coliform bacteria, viruses, protozoa) or toxic heavy metals (lead, arsenic, mercury).
- **Screening Purpose Only:** Because false positives (classifying unsafe water as potable) pose public health risks, this model must be used strictly as a preliminary physicochemical screening tool and **never** as a replacement for certified laboratory water testing.
