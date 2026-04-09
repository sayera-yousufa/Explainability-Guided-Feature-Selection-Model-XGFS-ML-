# Explainability-Guided Feature Selection Model (XGFS-ML)

## Overview
Machine learning models often achieve high accuracy but lack interpretability.  
This project proposes **XGFS-ML (Explainability-Guided Feature Selection Model)**, a framework that integrates **SHAP-based explainability with feature selection** to improve both model performance and transparency.

The model dynamically selects important features based on their contribution to predictions, reducing dimensionality while maintaining or improving accuracy.

---

## Key Objectives
- Improve **interpretability** of ML models using SHAP
- Perform **dynamic feature selection**
- Reduce **feature dimensionality**
- Maintain or improve **classification accuracy**
- Build a **generalizable framework** across datasets

---

## Methodology
Dataset → Preprocessing → SHAP Feature Selection → Model Training → Evaluation → Explanation

### Steps:
1. Data preprocessing (handling missing values, encoding, scaling)
2. SHAP-based feature importance calculation
3. Dynamic threshold-based feature selection
4. Model training on selected features
5. Evaluation using Stratified 5-Fold Cross Validation

---

## Models Used
- Logistic Regression
- Random Forest
- XGBoost

---

## Datasets Used

### 1. Breast Cancer Dataset
- Instances: 569  
- Features: 30 numerical  
- Task: Binary Classification (Benign / Malignant)

### 2. Telecom Churn Dataset
- Customer behavioral dataset  
- Task: Predict churn (Yes / No)

---

## Results

### Breast Cancer Dataset

| Model                | Before XGFS | After XGFS |
|---------------------|------------|------------|
| Logistic Regression | 0.9737     | 0.9789     |
| Random Forest       | 0.9561     | 0.9596     |
| XGBoost             | 0.9684     | 0.9631     |

✔ Feature reduction achieved  
✔ Accuracy maintained/improved  
✔ Better interpretability

---
### Telecom Churn Dataset

| Model                | Before XGFS        | After XGFS         |
|---------------------|------------------|------------------|
| Logistic Regression | 0.7745 ± 0.0162  | 0.8018 ± 0.0117  |
| Random Forest       | 0.7346 ± 0.0002  | 0.7995 ± 0.0070  |
| XGBoost             | 0.8002 ± 0.0110  | 0.8002 ± 0.0113  |

---
## Key Observations
- Significant improvement observed in **Telecom Churn dataset**, especially:
  - Logistic Regression (+ ~2.7%)
  - Random Forest (+ ~6.5%)
- Breast Cancer dataset maintains **high accuracy with reduced features**
- XGBoost remains stable across both datasets
- XGFS effectively reduces dimensionality while preserving performance
- Demonstrates **strong generalization across different domains**

--- 

## Visualizations

- ### Accuracy Comparison
![Accuracy Comparison](Accuracy_comparision_plot.png)

- ### Top SHAP Features
![Feature Importance](Feature_importance_plot.png)

- ### SHAP Summary Plot
![SHAP Summary](SHAP_Value_plot.png)

---

## Key Insights
- Features like **area_worst**, **concave_points_worst**, and **perimeter_worst** have the highest impact
- SHAP provides **clear interpretability of model decisions**
- Dynamic threshold ensures **adaptive feature selection**

---

## Evaluation Strategy
- Stratified **5-Fold Cross Validation**
- Metric: **Accuracy (mean ± std deviation)**

---

## Tech Stack
- Python
- Scikit-learn
- XGBoost
- SHAP
- Pandas, NumPy
- Matplotlib, Seaborn

##  Research Paper
This project is based on our published research:
**Explainability-Guided Feature Selection Model (XGFS-ML)**

[View Full Paper](https://www.irjet.net/archives/V13/i3/IRJET-V1303194.pdf)
