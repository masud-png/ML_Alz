#!/usr/bin/env python3
"""Part 3: SHAP Explainability Analysis"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import json, os
import shap
import joblib

np.random.seed(42)
plt.rcParams['figure.dpi'] = 150

BASE_DIR = "/Users/masud/masud_explorations/ML_Alz"
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Load data and models
X_test = np.load(os.path.join(MODELS_DIR, "X_test_processed.npy"))
y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))

with open(os.path.join(MODELS_DIR, "data_info.json"), "r") as f:
    data_info = json.load(f)
feature_names = data_info["feature_names"]

# Load metrics to determine best tree model
with open(os.path.join(MODELS_DIR, "all_metrics.json"), "r") as f:
    all_metrics = json.load(f)

# Find best tree-based model (RF or XGBoost)
tree_models = {m['Model']: m['F1-macro'] for m in all_metrics if m['Model'] in ['Random Forest', 'XGBoost']}
best_tree_name = max(tree_models, key=tree_models.get)
print(f"Best tree-based model: {best_tree_name} (F1={tree_models[best_tree_name]:.4f})")

if best_tree_name == "XGBoost":
    model = joblib.load(os.path.join(MODELS_DIR, "boosted_tree.joblib"))
else:
    model = joblib.load(os.path.join(MODELS_DIR, "random_forest.joblib"))

# Create SHAP explainer
print("Computing SHAP values...")
X_test_df = pd.DataFrame(X_test, columns=feature_names)

if best_tree_name == "XGBoost":
    explainer = shap.TreeExplainer(model)
else:
    explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test_df)

# For binary classification, shap_values might be a list [class_0, class_1]
if isinstance(shap_values, list):
    shap_vals = shap_values[1]  # Use class 1 (Alzheimer's)
else:
    shap_vals = shap_values

print(f"SHAP values shape: {shap_vals.shape}")

# ============ SHAP Summary Plot (Beeswarm) ============
print("Generating SHAP beeswarm plot...")
fig, ax = plt.subplots(figsize=(12, 10))
shap.summary_plot(shap_vals, X_test_df, show=False, max_display=20)
plt.title("SHAP Summary Plot (Beeswarm) - Feature Impact on Alzheimer's Prediction", 
          fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "shap_beeswarm.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: shap_beeswarm.png")

# ============ SHAP Bar Plot ============
print("Generating SHAP bar plot...")
fig, ax = plt.subplots(figsize=(12, 8))
shap.summary_plot(shap_vals, X_test_df, plot_type='bar', show=False, max_display=20)
plt.title("SHAP Feature Importance (Mean |SHAP Value|)", 
          fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "shap_bar.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: shap_bar.png")

# ============ SHAP Waterfall Plot ============
print("Generating SHAP waterfall plot for high-risk patient...")

# Find a high-risk patient (predicted Demented with high probability)
y_proba = model.predict_proba(X_test)[:, 1]
high_risk_indices = np.where((y_proba > 0.85) & (y_test == 1))[0]

if len(high_risk_indices) > 0:
    idx = high_risk_indices[0]
else:
    idx = np.argmax(y_proba)

print(f"Selected patient index: {idx}, Predicted prob: {y_proba[idx]:.4f}, Actual: {y_test[idx]}")

# Create Explanation object for waterfall
explanation = shap.Explanation(
    values=shap_vals[idx],
    base_values=explainer.expected_value if not isinstance(explainer.expected_value, list) else explainer.expected_value[1],
    data=X_test_df.iloc[idx].values,
    feature_names=feature_names
)

fig, ax = plt.subplots(figsize=(12, 8))
shap.plots.waterfall(explanation, show=False, max_display=15)
plt.title(f"SHAP Waterfall - High-Risk Patient (Pred Prob: {y_proba[idx]:.3f})", 
          fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "shap_waterfall.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: shap_waterfall.png")

# Save SHAP feature importance ranking for Streamlit
mean_abs_shap = np.abs(shap_vals).mean(axis=0)
shap_importance = pd.DataFrame({
    'Feature': feature_names,
    'Mean_SHAP': mean_abs_shap
}).sort_values('Mean_SHAP', ascending=False)

shap_importance.to_csv(os.path.join(PLOTS_DIR, "shap_importance.csv"), index=False)
print(f"\nTop 10 SHAP features:")
print(shap_importance.head(10).to_string(index=False))

# Save SHAP info for Streamlit
shap_info = {
    "best_tree_model": best_tree_name,
    "top_features": shap_importance.head(10)['Feature'].tolist(),
    "expected_value": float(explainer.expected_value) if not isinstance(explainer.expected_value, list) else float(explainer.expected_value[1]),
    "high_risk_idx": int(idx),
    "high_risk_prob": float(y_proba[idx])
}
with open(os.path.join(MODELS_DIR, "shap_info.json"), "w") as f:
    json.dump(shap_info, f, indent=2)

print("\n=== PART 3 COMPLETE ===")
