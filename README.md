# Credit Risk Assessment, Interest Rate Prediction & Borrower Segmentation

An end-to-end Machine Learning Capstone Project on the **Kaggle Credit Risk Dataset** (`credit_risk_dataset.csv`), covering Exploratory Data Analysis (EDA), Data Cleaning & Logical Outlier Filtering, Supervised Learning (Regression & Classification with Threshold Tuning), and Unsupervised Learning (K-Means Clustering & PCA 2D Projection).

# Quick Links
- **Final Report (PDF):** [View project_report.pdf](./project_report.pdf)
- **Google Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/10I67AU_j5DQnx0PPMCDNheu3KMVmsQqW?usp=sharing)
- **Notebook File:** [ML_Capstone_Credit_Risk_v4.ipynb](./notebooks/ML_Capstone_Credit_Risk_v4.ipynb)
- **Dataset:** [Credit Risk Dataset (Kaggle)](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
- **Repository:** [PoodyNady215/ML-Capstone-Project](https://github.com/PoodyNady215/ML-Capstone-Project)

---

## Team Members

| Student Name | ID | Role |
| :--- | :---: | :--- |
| **Abdelrahman Nady Sabet Abdelfahim** (عبدالرحمن نادي ثابت عبدالفهيم) | **2024019229** | **Team Leader** — Data Engineering & Pipeline Lead |
| **Abdelrahman Samir Mohamed Hussein** (عبدالرحمن سمير محمد حسين) | 2024030950 | Supervised Learning Lead |
| **Abdelrahman Gamal Kamal Sayed** (عبدالرحمن جمال كمال سيد) | 2024013462 | Unsupervised Learning & Documentation |

---

## Repository Structure

```text
ML-Capstone-Project/
├── data/
│   ├── credit_risk_dataset.csv          # Raw Kaggle dataset (32,581 × 12)
│   └── credit_risk_cleaned.csv          # Cleaned dataset for EDA & Clustering (32,409 × 12, 0 nulls)
├── notebooks/
│   └── ML_Capstone_Credit_Risk.ipynb    # Complete executable notebook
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
├── project_report.pdf                   # Full Capstone Project Report
└── README.md
```

---

## Key Methodology Highlights

1. **Data Quality Audit & Logical Cleaning:**
   - Audited **32,581 records × 12 features**: removed **165 exact duplicate rows**, imputed missing values in `loan_int_rate` (**9.56%**) and `person_emp_length` (**2.75%**), and filtered impossible data-entry outliers (`person_age > 80` up to 144, `person_emp_length > 60` up to 123, and a `$6,000,000` income anomaly), leaving **32,409 clean records**.
   - Identified class imbalance in `loan_status` (**78.1% Paid / 25,320** vs. **21.9% Default / 7,089**) and strong multicollinearity between `person_age` and `cb_person_cred_hist_length` (**0.88**).
2. **Preprocessing & Encoding Pipeline:**
   - Applied **One-Hot Encoding** to nominal features (`person_home_ownership`, `loan_intent`), **Ordinal/Label Encoding** to `loan_grade` (A–G) and `cb_person_default_on_file` (Y/N), and **`StandardScaler`** to numerical features using a stratified 80/20 split (**25,927 train** / **6,482 test**).
3. **Model Selection & Risk-Focused Tuning:**
   - **Regression:** Predicted `loan_int_rate` using Linear / Regularized Regression, achieving **R² = 0.9059** and **RMSE = 0.99%**.
   - **Classification:** Compared `LogisticRegression` (default `t = 0.50` vs. tuned `t = 0.40`), a 5-Fold CV pruned `DecisionTreeClassifier` (`max_depth = 10`, `t = 0.55`), and a `RandomForestClassifier` (200 trees, `t = 0.45`) to minimize costly False Negatives (missed defaults).
   - **Clustering:** Applied **K-Means (`K = 2`)** without the target label, validated via the Elbow Method (`-27.4%` inertia drop) and peak Silhouette Score (`0.3028`), and visualized on `Loan Amount vs. Loan % Income` and **PCA 2D** (`73.8%` explained variance).

---

## Final Model Comparison Summary

| Task | Model | Key Metrics (Test Set, N = 6,482) |
| :--- | :--- | :--- |
| **Regression** | `Linear / Regularized Regression` | MSE ≈ 0.98 \| RMSE = 0.99% \| **R² = 0.9059** |
| **Classification (Baseline)** | `LogisticRegression (Default t = 0.50)` | Acc = 89.25% \| Prec = 83.04% \| Rec = 63.89% \| FN = 512 |
| **Classification (Tuned)** | `LogisticRegression (Tuned t = 0.40)` | Acc = 88.83% \| Prec = 77.63% \| Rec = 68.76% \| FN = 443 |
| **Classification (Tree)** | `DecisionTree (max_depth = 10, t = 0.55)` | **Acc = 92.92%** \| **Prec = 95.62%** \| Rec = 70.87% \| FN = 413 |
| **Classification (Ensemble)** | **`RandomForest (200 Trees, t = 0.45)`** | Acc = 92.83% \| Prec = 93.20% \| **Rec = 72.50%** \| **FN = 390** |
| **Clustering** | `KMeans (K = 2) + PCA 2D` | Silhouette = 0.3028 \| PCA 2D = 73.8% Var \| 2 Risk Tiers |

---

## How to Run (Google Colab)

1. Upload `credit_risk_dataset.csv` to `/content/credit_risk_dataset.csv`.
2. Open `notebooks/ML_Capstone_Credit_Risk.ipynb` in Google Colab.
3. Click **Runtime → Run all**.
4. The notebook automatically generates the cleaned dataset and all 10 figures in `results/`.
