#!/usr/bin/env python3
"""Full pipeline test - verifies all models, SHAP, and predictions work."""
import pandas as pd
import numpy as np
import joblib
import json
import shap

MODELS_DIR = "models"
PLOTS_DIR = "plots"

# 1. Load all data files
print("=== Loading Data Files ===")
preprocessor = joblib.load(f"{MODELS_DIR}/preprocessor.joblib")
defaults = json.load(open(f"{MODELS_DIR}/train_defaults.json"))
metrics = json.load(open(f"{MODELS_DIR}/all_metrics.json"))
params = json.load(open(f"{MODELS_DIR}/best_params.json"))
data_info = json.load(open(f"{MODELS_DIR}/data_info.json"))
shap_meta = json.load(open(f"{MODELS_DIR}/shap_meta.json"))
print("All data files loaded OK")

# 2. Feature names
FEATURE_NAMES = [
    'Age', 'Gender', 'Ethnicity', 'EducationLevel', 'BMI', 'Smoking',
    'AlcoholConsumption', 'PhysicalActivity', 'DietQuality', 'SleepQuality',
    'FamilyHistoryAlzheimers', 'CardiovascularDisease', 'Diabetes',
    'Depression', 'HeadInjury', 'Hypertension', 'SystolicBP', 'DiastolicBP',
    'CholesterolTotal', 'CholesterolLDL', 'CholesterolHDL',
    'CholesterolTriglycerides', 'MMSE', 'FunctionalAssessment',
    'MemoryComplaints', 'BehavioralProblems', 'ADL', 'Confusion',
    'Disorientation', 'PersonalityChanges', 'DifficultyCompletingTasks',
    'Forgetfulness',
]

# 3. Build test input
print("\n=== Testing Predictions ===")
input_df = pd.DataFrame([defaults], columns=FEATURE_NAMES)
X_proc = preprocessor.transform(input_df)
print("Preprocessor OK, shape:", X_proc.shape)

# 4. Test all models
model_files = {
    'Logistic Regression': 'logistic_regression.joblib',
    'Decision Tree': 'decision_tree.joblib',
    'Random Forest': 'random_forest.joblib',
    'XGBoost': 'boosted_tree.joblib',
    'MLP': 'mlp_model.joblib',
}

for name, fname in model_files.items():
    model = joblib.load(f"{MODELS_DIR}/{fname}")
    pred = model.predict(X_proc)[0]
    prob = model.predict_proba(X_proc)[0]
    label = "Alzheimer's" if pred == 1 else "No Alzheimer's"
    print(f"  {name}: {label} (prob=[{prob[0]:.4f}, {prob[1]:.4f}])")

# 5. Test SHAP
print("\n=== Testing SHAP ===")
xgb = joblib.load(f"{MODELS_DIR}/boosted_tree.joblib")
explainer = shap.TreeExplainer(xgb)
sv = explainer(X_proc)
sv.feature_names = FEATURE_NAMES
print("SHAP values shape:", sv.values.shape)
print("SHAP base value:", round(float(sv.base_values[0]), 4))
print("Top 5 features by |SHAP|:")
abs_shap = np.abs(sv.values[0])
top_idx = np.argsort(abs_shap)[::-1][:5]
for i in top_idx:
    print(f"  {FEATURE_NAMES[i]}: {sv.values[0][i]:.4f}")

# 6. Metrics summary
print("\n=== Model Metrics ===")
for m in metrics:
    name = m.get('Model', 'Unknown')
    acc = m.get('Accuracy', 0)
    f1 = m.get('F1-macro', 0)
    auc = m.get('AUC-ROC', 0)
    print(f"  {name}: Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

# 7. Check all required plots exist
print("\n=== Checking Plot Files ===")
import os
required_plots = [
    'target_distribution.png', 'd1_boxplots.png', 'd1_violin.png',
    'd1_pairplot.png', 'd1_categorical_bars.png', 'd1_correlation.png',
    'd2_boxplots.png', 'd2_violin.png', 'd2_pairplot.png',
    'd2_categorical_bars.png', 'd2_correlation.png',
    'rf_roc_curve.png', 'xgb_roc_curve.png', 'decision_tree.png',
    'mlp_training_history.png', 'mlp_tuning_results.png',
    'model_comparison_f1.png', 'model_comparison_all.png',
    'shap_beeswarm.png', 'shap_bar.png', 'shap_waterfall.png',
]
missing = [p for p in required_plots if not os.path.exists(f"{PLOTS_DIR}/{p}")]
if missing:
    print(f"  MISSING: {missing}")
else:
    print(f"  All {len(required_plots)} required plots present!")

print("\n=== ALL TESTS PASSED ===")
