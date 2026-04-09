import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# ===============================
# LOAD DATASETS
# ===============================
df1 = pd.read_csv("Breast_cancer_dataset_research_paper.csv")
df2 = pd.read_csv("telecom_churn_dataset_research_paper.csv")


# ===============================
# FAST CROSS VALIDATION
# ===============================
def evaluate_cv(model, X, y):

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1   # parallel execution
    )

    return scores.mean(), scores.std()


# ===============================
# SHAP FEATURE SELECTION
# ===============================
def shap_feature_selection(X, y):

    model = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42
    )

    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    importance = np.abs(shap_values).mean(axis=0)

    feature_importance = pd.DataFrame({
        "feature": X.columns,
        "importance": importance
    }).sort_values(by="importance", ascending=False)

    # Dynamic threshold
    threshold = importance.mean() * 0.5

    selected_features = feature_importance[
        feature_importance["importance"] > threshold
    ]["feature"].tolist()

    # Ensure minimum features
    if len(selected_features) < 10:
        selected_features = feature_importance["feature"].iloc[:10].tolist()

    return selected_features, feature_importance, shap_values


# ===============================
# PIPELINE
# ===============================
def run_pipeline(df, target, dataset_name, show_plots=True):

    print(f"\n\n===== {dataset_name} =====")

    df = df.copy()

    # Convert target (Yes/No → 0/1)
    if df[target].dtype == 'object':
        df[target] = df[target].map({'Yes': 1, 'No': 0})

    X = df.drop(columns=[target])
    y = df[target]

    # Drop ID column if exists
    if 'customerID' in X.columns:
        X = X.drop(columns=['customerID'])

    # One-hot encoding
    X = pd.get_dummies(X, drop_first=True)

    # Handle missing values
    X = X.fillna(X.mean())

    # Scale once (faster)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ===========================
    # MODELS (NO SVM)
    # ===========================
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500),

        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            n_jobs=-1,
            random_state=42
        ),

        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42
        )
    }

    # ===========================
    # BEFORE XGFS
    # ===========================
    results_before = {}

    print("\n--- BEFORE XGFS ---")
    for name, model in models.items():
        mean_acc, std_acc = evaluate_cv(model, X_scaled, y)
        results_before[name] = mean_acc
        print(f"{name}: {mean_acc:.4f} ± {std_acc:.4f}")

    # ===========================
    # SHAP ANALYSIS
    # ===========================
    print("\nRunning SHAP Analysis...")
    selected_features, feature_importance, shap_values = shap_feature_selection(X, y)

    if show_plots:
        shap.summary_plot(shap_values, X)

    X_fs = X[selected_features]

    # Scale again after feature selection
    X_fs_scaled = scaler.fit_transform(X_fs)

    # ===========================
    # AFTER XGFS
    # ===========================
    results_after = {}

    print("\n--- AFTER XGFS ---")
    for name, model in models.items():
        mean_acc, std_acc = evaluate_cv(model, X_fs_scaled, y)
        results_after[name] = mean_acc
        print(f"{name}: {mean_acc:.4f} ± {std_acc:.4f}")

    # ===========================
    # PLOTS (ONLY MAIN DATASET)
    # ===========================
    if show_plots:

        labels = list(results_before.keys())
        before = list(results_before.values())
        after = list(results_after.values())

        x = np.arange(len(labels))

        plt.figure(figsize=(8,5))
        plt.bar(x-0.2, before, width=0.4, label="Before XGFS")
        plt.bar(x+0.2, after, width=0.4, label="After XGFS")

        plt.xticks(x, labels)
        plt.ylabel("Accuracy")
        plt.title(f"Accuracy Comparison - {dataset_name}")
        plt.legend()
        plt.show()

        plt.figure(figsize=(10,6))
        sns.barplot(x="importance", y="feature", data=feature_importance.head(10))
        plt.title(f"Top SHAP Features - {dataset_name}")
        plt.show()

    return results_before, results_after


# ===============================
# RUN PIPELINES
# ===============================
run_pipeline(df1, "diagnosis", "Breast Cancer Dataset", show_plots=True)
run_pipeline(df2, "Churn", "Telecom Dataset", show_plots=False)