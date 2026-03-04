#!/usr/bin/env python3
"""Part 2: Predictive Analytics - All Models for Dataset 1"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import json, os, time

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, auc,
                             classification_report, confusion_matrix)
import xgboost as xgb
import joblib

np.random.seed(42)
sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150

BASE_DIR = "/Users/masud/masud_explorations/ML_Alz"
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ============================================================
# 2.1 DATA PREPARATION
# ============================================================
print("=" * 70)
print("2.1 DATA PREPARATION")
print("=" * 70)

df1 = pd.read_csv(os.path.join(BASE_DIR, "alzheimers_data.csv"))
df1 = df1.drop(columns=["PatientID", "DoctorInCharge"], errors="ignore")

print(f"Dataset shape: {df1.shape}")
print(f"Missing values: {df1.isnull().sum().sum()}")
print(f"Target distribution:\n{df1['Diagnosis'].value_counts()}")

# Define X and y
X = df1.drop(columns=["Diagnosis"])
y = df1["Diagnosis"]

# Identify feature types
numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print(f"\nNumerical features ({len(numerical_features)}): {numerical_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

# 70/30 train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
print(f"\nTrain set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"Train target dist: {y_train.value_counts().to_dict()}")
print(f"Test target dist: {y_test.value_counts().to_dict()}")

# Preprocessing pipeline
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

if categorical_features:
    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])
else:
    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, numerical_features)
    ])

# Fit preprocessor and transform
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Get feature names after preprocessing
feature_names = numerical_features.copy()
if categorical_features:
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    feature_names += cat_feature_names

print(f"\nProcessed features: {X_train_processed.shape[1]}")
print(f"Feature names: {feature_names}")

# Save preprocessor and data info
joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor.joblib"))
data_info = {
    "numerical_features": numerical_features,
    "categorical_features": categorical_features,
    "feature_names": feature_names,
    "train_size": int(X_train.shape[0]),
    "test_size": int(X_test.shape[0]),
    "class_ratio": float(y_train.value_counts()[1] / y_train.value_counts()[0])
}
with open(os.path.join(MODELS_DIR, "data_info.json"), "w") as f:
    json.dump(data_info, f, indent=2)

# Save train medians/modes for Streamlit defaults
train_defaults = {}
for col in numerical_features:
    train_defaults[col] = float(X_train[col].median())
for col in categorical_features:
    train_defaults[col] = str(X_train[col].mode()[0])
with open(os.path.join(MODELS_DIR, "train_defaults.json"), "w") as f:
    json.dump(train_defaults, f, indent=2)

# Helper function to evaluate models
def evaluate_model(model, X_test, y_test, model_name, is_pipeline=False):
    y_pred = model.predict(X_test)
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, 'decision_function'):
        y_proba = model.decision_function(X_test)
    else:
        y_proba = y_pred.astype(float)
    
    metrics = {
        'Model': model_name,
        'Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred, average='macro'), 4),
        'Recall': round(recall_score(y_test, y_pred, average='macro'), 4),
        'F1-macro': round(f1_score(y_test, y_pred, average='macro'), 4),
        'AUC-ROC': round(roc_auc_score(y_test, y_proba), 4)
    }
    
    print(f"\n{model_name} Results:")
    for k, v in metrics.items():
        if k != 'Model':
            print(f"  {k}: {v}")
    
    return metrics, y_pred, y_proba

all_metrics = []

# ============================================================
# 2.2 LOGISTIC REGRESSION BASELINE
# ============================================================
print("\n" + "=" * 70)
print("2.2 LOGISTIC REGRESSION BASELINE")
print("=" * 70)

lr_model = LogisticRegression(
    max_iter=1000, random_state=42, class_weight='balanced'
)
lr_model.fit(X_train_processed, y_train)

lr_metrics, lr_pred, lr_proba = evaluate_model(
    lr_model, X_test_processed, y_test, "Logistic Regression"
)
all_metrics.append(lr_metrics)

joblib.dump(lr_model, os.path.join(MODELS_DIR, "logistic_regression.joblib"))
print("Saved: logistic_regression.joblib")

# ============================================================
# 2.3 DECISION TREE / CART
# ============================================================
print("\n" + "=" * 70)
print("2.3 DECISION TREE / CART")
print("=" * 70)

dt_param_grid = {
    'max_depth': [3, 5, 7, 10],
    'min_samples_leaf': [5, 10, 20, 50]
}

dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    dt_param_grid, cv=5, scoring='f1_macro', n_jobs=-1, verbose=0
)
dt_grid.fit(X_train_processed, y_train)

print(f"Best params: {dt_grid.best_params_}")
print(f"Best CV F1-macro: {dt_grid.best_score_:.4f}")

dt_model = dt_grid.best_estimator_
dt_metrics, dt_pred, dt_proba = evaluate_model(
    dt_model, X_test_processed, y_test, "Decision Tree"
)
all_metrics.append(dt_metrics)

# Visualize tree if max_depth <= 5
best_depth = dt_grid.best_params_['max_depth']
if best_depth <= 5:
    fig, ax = plt.subplots(figsize=(24, 12))
    plot_tree(dt_model, filled=True, feature_names=feature_names,
              class_names=["No Alzheimer's", "Alzheimer's"], ax=ax,
              rounded=True, fontsize=8, proportion=True)
    ax.set_title(f"Decision Tree (max_depth={best_depth})", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "decision_tree.png"), bbox_inches="tight")
    plt.close()
    print("Saved: decision_tree.png")
else:
    print(f"Tree depth={best_depth} is too deep to display clearly.")

joblib.dump(dt_model, os.path.join(MODELS_DIR, "decision_tree.joblib"))
print("Saved: decision_tree.joblib")

# ============================================================
# 2.4 RANDOM FOREST
# ============================================================
print("\n" + "=" * 70)
print("2.4 RANDOM FOREST")
print("=" * 70)

rf_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 8],
    'class_weight': ['balanced']
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_param_grid, cv=5, scoring='f1_macro', n_jobs=-1, verbose=0
)
rf_grid.fit(X_train_processed, y_train)

print(f"Best params: {rf_grid.best_params_}")
print(f"Best CV F1-macro: {rf_grid.best_score_:.4f}")

rf_model = rf_grid.best_estimator_
rf_metrics, rf_pred, rf_proba = evaluate_model(
    rf_model, X_test_processed, y_test, "Random Forest"
)
all_metrics.append(rf_metrics)

# ROC Curve for Random Forest
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_rf, tpr_rf, 'b-', linewidth=2, label=f'Random Forest (AUC = {rf_metrics["AUC-ROC"]:.4f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('Random Forest - ROC Curve', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "rf_roc_curve.png"), bbox_inches="tight")
plt.close()
print("Saved: rf_roc_curve.png")

joblib.dump(rf_model, os.path.join(MODELS_DIR, "random_forest.joblib"))
print("Saved: random_forest.joblib")

# ============================================================
# 2.5 BOOSTED TREES - XGBoost
# ============================================================
print("\n" + "=" * 70)
print("2.5 BOOSTED TREES - XGBoost")
print("=" * 70)

# Calculate scale_pos_weight for imbalanced classes
neg_count = int((y_train == 0).sum())
pos_count = int((y_train == 1).sum())
scale_pos_weight = neg_count / pos_count
print(f"scale_pos_weight: {scale_pos_weight:.2f}")

xgb_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 4, 5, 6],
    'learning_rate': [0.01, 0.05, 0.1]
}

xgb_grid = GridSearchCV(
    xgb.XGBClassifier(
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        use_label_encoder=False
    ),
    xgb_param_grid, cv=5, scoring='f1_macro', n_jobs=-1, verbose=0
)
xgb_grid.fit(X_train_processed, y_train)

print(f"Best params: {xgb_grid.best_params_}")
print(f"Best CV F1-macro: {xgb_grid.best_score_:.4f}")

xgb_model = xgb_grid.best_estimator_
xgb_metrics, xgb_pred, xgb_proba = evaluate_model(
    xgb_model, X_test_processed, y_test, "XGBoost"
)
all_metrics.append(xgb_metrics)

# ROC Curve for XGBoost
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_proba)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_xgb, tpr_xgb, 'r-', linewidth=2, label=f'XGBoost (AUC = {xgb_metrics["AUC-ROC"]:.4f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('XGBoost - ROC Curve', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "xgb_roc_curve.png"), bbox_inches="tight")
plt.close()
print("Saved: xgb_roc_curve.png")

# Combined ROC curves
fig, ax = plt.subplots(figsize=(8, 6))
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)
fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_proba)
ax.plot(fpr_lr, tpr_lr, linewidth=2, label=f'Logistic Regression (AUC = {lr_metrics["AUC-ROC"]:.4f})')
ax.plot(fpr_dt, tpr_dt, linewidth=2, label=f'Decision Tree (AUC = {dt_metrics["AUC-ROC"]:.4f})')
ax.plot(fpr_rf, tpr_rf, linewidth=2, label=f'Random Forest (AUC = {rf_metrics["AUC-ROC"]:.4f})')
ax.plot(fpr_xgb, tpr_xgb, linewidth=2, label=f'XGBoost (AUC = {xgb_metrics["AUC-ROC"]:.4f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - All Models', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "all_roc_curves.png"), bbox_inches="tight")
plt.close()
print("Saved: all_roc_curves.png")

joblib.dump(xgb_model, os.path.join(MODELS_DIR, "boosted_tree.joblib"))
print("Saved: boosted_tree.joblib")

# Save all metrics so far
with open(os.path.join(MODELS_DIR, "all_metrics.json"), "w") as f:
    json.dump(all_metrics, f, indent=2)

# Save best hyperparameters
best_params = {
    "Logistic Regression": {"max_iter": 1000, "class_weight": "balanced"},
    "Decision Tree": dt_grid.best_params_,
    "Random Forest": rf_grid.best_params_,
    "XGBoost": xgb_grid.best_params_
}
with open(os.path.join(MODELS_DIR, "best_params.json"), "w") as f:
    json.dump(best_params, f, indent=2)

# Save processed data for MLP training
np.save(os.path.join(MODELS_DIR, "X_train_processed.npy"), X_train_processed)
np.save(os.path.join(MODELS_DIR, "X_test_processed.npy"), X_test_processed)
np.save(os.path.join(MODELS_DIR, "y_train.npy"), y_train.values)
np.save(os.path.join(MODELS_DIR, "y_test.npy"), y_test.values)

print("\n" + "=" * 70)
print("PART 2 (Models 1-4) COMPLETE")
print("=" * 70)
print(f"\nMetrics summary:")
metrics_df = pd.DataFrame(all_metrics)
print(metrics_df.to_string(index=False))
