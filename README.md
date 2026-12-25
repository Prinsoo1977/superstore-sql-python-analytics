# superstore-sql-python-analytics
End-to-end analytics pipeline using SQL Server (T-SQL) for data cleaning and Python (pandas, scikit-learn, seaborn) for statistical EDA, PCA/K-Means clustering, and predictive modeling.

# Superstore End-to-End Analytics: SQL Data Cleaning, Statistical EDA & Machine Learning

## Project Overview
An end-to-end data science and analytics pipeline built on the 9,994-row **Superstore Retail** dataset. Raw CSV transactions were ingested into **SQL Server**, audited and cleaned into a production reporting view (`dbo.vw_Superstore_Clean`), and queried directly into **Python** via `pyodbc` for statistical exploratory data analysis, unsupervised segmentation (**PCA + K-Means**), and **Machine Learning** profitability prediction.

## Tech Stack
* **Database & ETL:** SQL Server (`SQLEXPRESS`), T-SQL (`CTE`s, `ROW_NUMBER()`, `COALESCE()`, `TRIM()`, `CAST()`, `CREATE VIEW`)
* **Python Analytics & Visualization:** `pyodbc`, `pandas`, `numpy`, `matplotlib`, `seaborn` (developed in Positron IDE)
* **Machine Learning & Multivariate Stats:** `scikit-learn` (`StandardScaler`, `PCA`, `KMeans`, `LinearRegression`, `LogisticRegression`, `BaggingClassifier`, `RandomForestClassifier`, `GridSearchCV`)

## Key Business & Analytical Findings
1. **Data Quality Remediation (SQL):** Identified and deduplicated **8 duplicate order-product lines**, imputed missing `Postal_Code` (`05401` for Burlington, VT), padded truncated 4-digit East Coast ZIP codes, and trimmed trailing whitespace across 13 categorical fields.
2. **The 20% Discount Break-Even Threshold (EDA):** Correlation (`r = -0.86`) and linear regression revealed that profit margins turn systematically negative once discounts exceed **20%**, with **Tables** (`26%` avg discount) and **Binders** (`37%` avg discount) driving the largest net losses.
3. **Multivariate Order Personas (PCA & K-Means):** Projected 6 standardized transaction metrics onto 2 Principal Components and segmented orders into 3 data-driven personas (*Deep-Discount Loss Makers*, *Standard Everyday Orders*, and *High-Value Profit Drivers*), visually separated via 95% confidence ellipses.
4. **Profitability Prediction (Machine Learning):** Evaluated Multiple Linear Regression ($R^2$ / RMSE) alongside classification models predicting order profitability (`Profit > $0`). **Tuned Random Forest (`GridSearchCV`, 5-fold CV)** outperformed Logistic Regression and Bagging across Accuracy, F1-Score, and ROC-AUC.

## Key Visualizations

### Discount Rate vs. Profit Margin Regression
![Discount Regression](images/discount_profit_regression.png)

### Dichotomous PCA Biplot with 95% Confidence Ovals
![PCA Biplot](images/pca_biplot_ovals.png)

### ROC Curve Comparison & Tuned Random Forest Confusion Matrix
![ROC Curves](images/roc_curve_comparison.png)
![Confusion Matrix](images/confusion_matrix_rf.png)

## Repository Structure
* `sql/01_superstore_data_cleaning.sql` — Staging backup, duplicate removal, ZIP code standardization, and `dbo.vw_Superstore_Clean`.
* `python/01_eda_and_visualizations.py` — Live `pyodbc` extraction, `pandas` aggregations, correlation heatmap, and trend visualizations.
* `python/02_pca_clustering_and_ml_models.py` — PCA dimensionality reduction, K-Means Elbow/Persona clustering, ROC curves, Confusion Matrix, and `GridSearchCV` hyperparameter tuning.
