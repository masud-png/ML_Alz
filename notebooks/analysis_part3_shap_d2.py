#!/usr/bin/env python3
"""SHAP Explainability Analysis for Dataset 2 — Alzheimer's Prediction Dataset.
Uses XGBoost (best AUC-ROC model) with TreeExplainer."""
import os, json, sys
import numpy as np
import joblib
import functools
print = functools.partial(print, flush=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap

MODELS_DIR = "/Users/masud/masud_explorations/ML_Alz/models_d2"
PLOTS_DIR = "/Users/masud/masud_explorations/ML_Alz/plots_d2"

# Load data and model
print("Loading data and model...")
X_train = np.load(os.path.join(MODELS_DIR, "X_train_processed.npy"))
X_test = np.load(os.path.join(MODELS_DIR, "X_test_processed.npy"))
y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))

with open(os.path.join(MODELS_DIR, "data_info.json")) as f:
    data_info = json.load(f)
feature_names = data_info["feature_names"]

# Use XGBoost (best AUC tied with RF, but standard for SHAP TreeExplainer)
model = joblib.load(os.path.join(MODELS_DIR, "boosted_tree.joblib"))
print(f"Model: XGBoost")
print(f"Features: {len(feature_names)}")
print(f"X_test shape: {X_test.shape}")

# ============ SHAP TreeExplainer ============
print("\nCreating SHAP TreeExplainer...")
explainer = shap.TreeExplainer(model)

# Compute SHAP values on a subsample of test set (2000 samples for speed)
np.random.seed(42)
n_shap = min(2000, len(X_test))
idx = np.random.choice(len(X_test), size=n_shap, replace=False)
X_shap = X_test[idx]
y_shap = y_test[idx]

print(f"Computing SHAP values for {n_shap} samples...")
shap_values = explainer.shap_values(X_shap)
print(f"SHAP values shape: {np.array(shap_values).shape}")

# Save explainer
joblib.dump(explainer, os.path.join(MODELS_DIR, "shap_explainer.joblib"))
print("Saved: shap_explainer.joblib")

# ============ 1. Beeswarm Plot ============
print("\nGenerating beeswarm plot...")
fig = plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values, X_shap, feature_names=feature_names,
                  max_display=20, show=False)
plt.title("SHAP Beeswarm Plot — Dataset 2 (XGBoost)", fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "shap_beeswarm.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_beeswarm.png")

# ============ 2. Bar Plot (mean |SHAP|) ============
print("Generating bar plot...")
fig = plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values, X_shap, feature_names=feature_names,
                  plot_type="bar", max_display=20, show=False)
plt.title("SHAP Feature Importance — Dataset 2 (XGBoost)", fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "shap_bar.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_bar.png")

# ============ 3. Waterfall Plot (high-risk patient) ============
print("Generating waterfall plot...")
# Find a high-risk patient (true positive with high predicted probability)
y_prob = model.predict_proba(X_shap)[:, 1]
tp_mask = (y_shap == 1) & (y_prob > 0.7)
if tp_mask.sum() > 0:
    # Pick the one with highest probability
    tp_indices = np.where(tp_mask)[0]
    best_tp = tp_indices[np.argmax(y_prob[tp_mask])]
    sample_idx = best_tp
    print(f"  Selected high-risk patient: index={sample_idx}, prob={y_prob[sample_idx]:.4f}")
else:
    # Fallback: highest probability positive case
    pos_mask = y_shap == 1
    if pos_mask.sum() > 0:
        sample_idx = np.where(pos_mask)[0][np.argmax(y_prob[pos_mask])]
    else:
        sample_idx = np.argmax(y_prob)
    print(f"  Selected patient: index={sample_idx}, prob={y_prob[sample_idx]:.4f}")

fig = plt.figure(figsize=(12, 8))
explanation = shap.Explanation(
    values=shap_values[sample_idx],
    base_values=explainer.expected_value,
    data=X_shap[sample_idx],
    feature_names=feature_names
)
shap.waterfall_plot(explanation, max_display=15, show=False)
plt.title("SHAP Waterfall — High-Risk Patient — Dataset 2", fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "shap_waterfall.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_waterfall.png")

# ============ Save SHAP metadata ============
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_features = sorted(zip(feature_names, mean_abs_shap), key=lambda x: -x[1])

shap_meta = {
    "model": "XGBoost",
    "n_samples": n_shap,
    "expected_value": float(explainer.expected_value),
    "top_features": [{"feature": f, "mean_abs_shap": round(float(v), 6)} for f, v in top_features[:15]],
    "waterfall_sample_idx": int(sample_idx),
    "waterfall_sample_prob": round(float(y_prob[sample_idx]), 4)
}

with open(os.path.join(MODELS_DIR, "shap_meta.json"), "w") as f:
    json.dump(shap_meta, f, indent=2)
print("Saved: shap_meta.json")

print("\n=== SHAP ANALYSIS COMPLETE ===")
print("\nTop 10 features by mean |SHAP|:")
for i, (feat, val) in enumerate(top_features[:10], 1):
    print(f"  {i}. {feat}: {val:.6f}")
