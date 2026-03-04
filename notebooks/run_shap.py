#!/usr/bin/env python3
"""SHAP Explainability Analysis - Part 3"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import joblib
import shap

BASE = "/Users/masud/masud_explorations/ML_Alz"
PLOTS = os.path.join(BASE, "plots")
MODELS = os.path.join(BASE, "models")

print("Loading models and data...", flush=True)

# Load best tree model (XGBoost had highest F1)
xgb_model = joblib.load(os.path.join(MODELS, "boosted_tree.joblib"))
rf_model = joblib.load(os.path.join(MODELS, "random_forest.joblib"))
preprocessor = joblib.load(os.path.join(MODELS, "preprocessor.joblib"))

X_test_processed = np.load(os.path.join(MODELS, "X_test_processed.npy"))
X_train_processed = np.load(os.path.join(MODELS, "X_train_processed.npy"))
y_test = np.load(os.path.join(MODELS, "y_test.npy"))

# Load feature names
with open(os.path.join(MODELS, "data_info.json"), "r") as f:
    data_info = json.load(f)
feature_names = data_info["numerical_features"]
print("Features:", feature_names, flush=True)
print("X_test shape:", X_test_processed.shape, flush=True)

# Use XGBoost (best F1-macro)
best_model = xgb_model
model_name = "XGBoost"
print("Using", model_name, "for SHAP analysis", flush=True)

# Create SHAP explainer
print("Computing SHAP values...", flush=True)
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test_processed)
print("SHAP values shape:", np.array(shap_values).shape, flush=True)

# Create feature names DataFrame for SHAP plots
X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)

# 1. Beeswarm summary plot
print("Generating beeswarm plot...", flush=True)
fig = plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values, X_test_df, show=False, max_display=20)
plt.title("SHAP Beeswarm Summary Plot (XGBoost)", fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "shap_beeswarm.png"), bbox_inches='tight', dpi=150)
plt.close()
print("Saved shap_beeswarm.png", flush=True)

# 2. Bar plot of mean absolute SHAP values
print("Generating bar plot...", flush=True)
fig = plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values, X_test_df, plot_type='bar', show=False, max_display=20)
plt.title("SHAP Feature Importance (Mean |SHAP|)", fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "shap_bar.png"), bbox_inches='tight', dpi=150)
plt.close()
print("Saved shap_bar.png", flush=True)

# 3. Waterfall plot for a high-risk patient
print("Generating waterfall plot...", flush=True)
y_pred_proba = best_model.predict_proba(X_test_processed)[:, 1]
high_risk_indices = np.where((y_test == 1) & (y_pred_proba > 0.8))[0]
if len(high_risk_indices) > 0:
    idx = high_risk_indices[0]
else:
    idx = np.argmax(y_pred_proba)
print("Selected patient index:", idx, "with predicted prob:", y_pred_proba[idx], flush=True)

# Use SHAP Explanation object for waterfall
explanation = shap.Explanation(
    values=shap_values[idx],
    base_values=explainer.expected_value,
    data=X_test_processed[idx],
    feature_names=feature_names
)

fig = plt.figure(figsize=(12, 8))
shap.plots.waterfall(explanation, show=False, max_display=15)
plt.title("SHAP Waterfall Plot - High Risk Patient", fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "shap_waterfall.png"), bbox_inches='tight', dpi=150)
plt.close()
print("Saved shap_waterfall.png", flush=True)

# Save SHAP importance rankings
mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_importance = pd.DataFrame({
    'Feature': feature_names,
    'Mean_Abs_SHAP': mean_abs_shap
}).sort_values('Mean_Abs_SHAP', ascending=False)
shap_importance.to_csv(os.path.join(PLOTS, "shap_importance.csv"), index=False)
print("\nSHAP Feature Importance Ranking:", flush=True)
print(shap_importance.to_string(index=False), flush=True)

# Save top features for Streamlit interactive widget
top_features = shap_importance.head(8)['Feature'].tolist()
shap_meta = {
    "best_model": model_name,
    "top_features": top_features,
    "expected_value": float(explainer.expected_value),
    "high_risk_patient_idx": int(idx),
    "high_risk_patient_prob": float(y_pred_proba[idx])
}
with open(os.path.join(MODELS, "shap_meta.json"), "w") as f:
    json.dump(shap_meta, f, indent=2)

# Save explainer
joblib.dump(explainer, os.path.join(MODELS, "shap_explainer.joblib"))

print("\n=== SHAP ANALYSIS COMPLETE ===", flush=True)
