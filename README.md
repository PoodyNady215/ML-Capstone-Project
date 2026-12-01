# Heart Disease Prediction & Clinical Data Analysis

An end-to-end, **leakage-free** Machine Learning Capstone Project on the **UCI Heart Disease Dataset** (`heart_disease_uci.csv`), covering Exploratory Data Analysis (EDA), Cohort Bias Auditing, Preprocessing, Supervised Learning (Regression & Classification), and Unsupervised Learning (K-Means Clustering & PCA).

## Quick Links
* **Final Report (PDF):** [View project_report.pdf](./project_report.pdf)
* **Google Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1fy1TWWPVuIEoKdbJXHCsIcalDUwuXcL6?usp=sharing)
* **Notebook File:** [ML_Capstone_Heart_Disease.ipynb](./notebooks/ML_Capstone_Heart_Disease.ipynb)
* **Dataset:** [UCI Heart Disease Dataset (Kaggle)](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
* **Repository:** [PoodyNady215/ML-Capstone-Project](https://github.com/PoodyNady215/ML-Capstone-Project)

---

## Team Members

| Student Name | ID | Role |
| :--- | :---: | :--- |
| **Abdelrahman Nady Thabet Abdelfahim** (عبدالرحمن نادي ثابت عبدالفهيم) | **2024019229** | **Team Leader** — Data Engineering & Pipeline Lead |
| **Abdelrahman Samir Mohamed Hussein** (عبدالرحمن سمير محمد حسين) | 2024030950 | Supervised Learning Lead |
| **Abdelrahman Gamal Kamal Sayed** (عبدالرحمن جمال كمال سيد) | 2024013462 | Unsupervised Learning & Documentation |

---

## Repository Structure

```text
ML-Capstone-Project/
├── data/
│   ├── heart_disease_uci.csv          # Raw UCI dataset (920 × 16)
│   └── heart_cleaned.csv              # Cleaned dataset for EDA & Clustering (918 × 12, 0 nulls)
├── notebooks/
│   └── ML_Capstone_Heart_Disease.ipynb # Complete 8-section executable notebook
├── results/
│   ├── 01_missing_values_before.png
│   ├── 02_boxplots_before.png
│   ├── 03_eda_distributions.png
│   ├── 04_boxplots_after.png
│   ├── 05_eda_target_and_corr.png
│   ├── 06_regression_actual_vs_pred.png
│   ├── 07_dt_depth_tuning.png
│   ├── 08_confusion_matrices.png
│   ├── 09_elbow_and_silhouette.png
│   └── 10_kmeans_clusters_and_pca.png
├── project_report.pdf                 # Full Capstone Project Report
└── README.md
```

---

## Key Methodology Highlights

1. **Data Quality & Hospital Cohort Audit:**
   - Audited 920 records × 16 features: removed 2 exact duplicate rows (excluding `id`), flagged 172 physiologically impossible zeros in `chol` and 1 in `trestbps`, and dropped `ca` (66.41% missing) and `thal` (52.83% missing) using a 50% missingness threshold.
   - Identified severe hospital cohort confounding in `dataset` (e.g., Switzerland has 100% `chol == 0` and 93.5% disease prevalence), justifying dropping `dataset` and avoiding naive zero-imputation.
2. **Leakage-Free Preprocessing Pipeline:**
   - Separated deterministic row-level cleaning (`df_base`) from fold-isolated statistical transformations.
   - Wrapped `SimpleImputer` (median/mode), custom `IQRCapper(factor=1.5)`, `OneHotEncoder(drop='first')`, and `StandardScaler` (applied strictly to continuous numerical features) inside a `scikit-learn` `ColumnTransformer` + `Pipeline` fit only on training folds.
3. **Model Selection & Clinical Tuning:**
   - **Regression:** Predicted maximum heart rate (`thalch`) on the 863 rows with real observations (excluding `target`) using `LinearRegression`, `Ridge`, and `Lasso`.
   - **Classification:** Compared `LogisticRegression` at default (`t = 0.50`) and clinical (`t = 0.40`, validated on training 5-Fold CV) thresholds against a `DecisionTreeClassifier` tuned strictly via 5-Fold CV (`max_depth = 3`).
   - **Clustering:** Applied K-Means (`K = 2`) on the 5 standardized continuous features without `target`, validated with Elbow Method + Silhouette Score, and visualized with centroids on `Age vs Max Heart Rate` and `PCA 2D`.

---

## Final Model Comparison Summary

| Task | Model | Key Metrics (Test Set) |
| :--- | :--- | :--- |
| **Fair Baseline (Regression)** | `LinearRegression` (Naive fill + Scaler, N=863) | MSE = 459.40 \| RMSE = 21.43 bpm \| R² = 0.3409 |
| **Fair Baseline (Classification)** | `LogisticRegression` (Naive fill + Scaler, N=918) | Acc = 82.61% \| Prec = 83.02% \| Rec = 86.27% \| F1 = 84.62% |
| **Regression (Linear)** | `LinearRegression` (Pipeline) | MSE = 485.37 \| RMSE = 22.03 bpm \| R² = 0.3036 |
| **Regression (Regularized)** | `Ridge (a=1.0)` / `Lasso (a=0.5)` | Ridge RMSE = 22.04 (R² = 0.3033) \| Lasso RMSE = 22.77 (R² = 0.2560) |
| **Classification (Default)** | `LogisticRegression (t = 0.50)` | Acc = 80.43% \| Prec = 80.56% \| Rec = 85.29% \| F1 = 82.86% (FN = 15) |
| **Classification (Tuned)** | **`LogisticRegression (t = 0.40)`** | **Acc = 81.52% \| Prec = 78.33% \| Rec = 92.16% \| F1 = 84.68% (FN = 8)** |
| **Classification (Tree)** | `DecisionTree (max_depth = 3)` | Acc = 75.54% \| Prec = 71.43% \| Rec = 93.14% \| F1 = 80.85% (FN = 7) |
| **Clustering** | `KMeans (K = 2) + PCA 2D` | Silhouette = 0.2034 \| PCA 2D = 53.3% Var \| Disease Rates: **36% vs. 76%** |

---

## How to Run (Google Colab)

1. Upload `heart_disease_uci.csv` to `/content/heart_disease_uci.csv`.
2. Open `notebooks/ML_Capstone_Heart_Disease.ipynb` in Google Colab.
3. Click **Runtime → Run all**.
4. The notebook automatically generates `data/heart_cleaned.csv` and all 10 figures in `results/`.
