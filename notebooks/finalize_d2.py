#!/usr/bin/env python3
"""Finalize D2 pipeline: metrics JSON, ROC curves, comparison plots.
Uses saved MLP metrics to avoid TF re-prediction hang."""
import os, json, sys
import numpy as np
import joblib
import functools
print = functools.partial(print, flush=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)

MODELS_DIR = "/Users/masud/masud_explorations/ML_Alz/models_d2"
PLOTS_DIR = "/Users/masud/masud_explorations/ML_Alz/plots_d2"

X_test = np.load(os.path.join(MODELS_DIR, "X_test_processed.npy"))
y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))
print(f"Test set: {X_test.shape[0]} samples")

# Load and evaluate sklearn models only
sklearn_models = [
    ("Logistic Regression", "logistic_regression.joblib"),
    ("Decision Tree", "decision_tree.joblib"),
    ("Random Forest", "random_forest.joblib"),
    ("XGBoost", "boosted_tree.joblib"),
]

all_metrics = []
roc_data = {}

for name, fname in sklearn_models:
    model = joblib.load(os.path.join(MODELS_DIR, fname))
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average='macro'), 4),
        "Recall": round(recall_score(y_test, y_pred, average='macro'), 4),
        "F1-macro": round(f1_score(y_test, y_pred, average='macro'), 4),
        "AUC-ROC": round(roc_auc_score(y_test, y_prob), 4)
    }
    all_metrics.append(metrics)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, metrics["AUC-ROC"])
    print(f"  {name}: Acc={metrics['Accuracy']}, F1={metrics['F1-macro']}, AUC={metrics['AUC-ROC']}")

# Add MLP from saved training output (avoid TF re-prediction)
mlp_out = json.load(open(os.path.join(MODELS_DIR, "mlp_output.json")))
mlp_m = mlp_out["metrics"]
mlp_metrics = {
    "Model": "MLP Neural Network",
    "Accuracy": mlp_m["accuracy"],
    "Precision": mlp_m["precision"],
    "Recall": mlp_m["recall"],
    "F1-macro": mlp_m["f1"],
    "AUC-ROC": mlp_m["auc"]
}
all_metrics.append(mlp_metrics)
print(f"  MLP Neural Network: Acc={mlp_m['accuracy']}, F1={mlp_m['f1']}, AUC={mlp_m['auc']} (from saved)")

# Save all_metrics.json
with open(os.path.join(MODELS_DIR, "all_metrics.json"), "w") as f:
    json.dump(all_metrics, f, indent=2)
print("Saved: all_metrics.json")

# Save best_params.json
best_params = {}
lr = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.joblib"))
best_params["Logistic Regression"] = {"C": float(lr.C), "solver": lr.solver, "class_weight": "balanced"}
dt = joblib.load(os.path.join(MODELS_DIR, "decision_tree.joblib"))
best_params["Decision Tree"] = {"max_depth": int(dt.max_depth), "min_samples_leaf": int(dt.min_samples_leaf)}
rf = joblib.load(os.path.join(MODELS_DIR, "random_forest.joblib"))
best_params["Random Forest"] = {"n_estimators": int(rf.n_estimators), "max_depth": int(rf.max_depth)}
xgb_model = joblib.load(os.path.join(MODELS_DIR, "boosted_tree.joblib"))
best_params["XGBoost"] = {"n_estimators": int(xgb_model.n_estimators), "max_depth": int(xgb_model.max_depth),
                           "learning_rate": float(xgb_model.learning_rate)}
best_params["MLP Neural Network"] = mlp_out["best_config"]

with open(os.path.join(MODELS_DIR, "best_params.json"), "w") as f:
    json.dump(best_params, f, indent=2)
print("Saved: best_params.json")

# ============ ROC Curves (sklearn models only — MLP ROC needs TF) ============
colors = ['#2196F3', '#FF9800', '#4CAF50', '#F44336', '#9C27B0']
fig, ax = plt.subplots(figsize=(10, 8))
for i, (name, (fpr, tpr, auc_val)) in enumerate(roc_data.items()):
    ax.plot(fpr, tpr, color=colors[i], linewidth=2, label=f'{name} (AUC={auc_val:.4f})')
# Add MLP as a point annotation since we have the AUC but not the curve
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves \u2014 All Models \u2014 Dataset 2', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.text(0.55, 0.25, f'MLP AUC = {mlp_m["auc"]:.4f}\n(curve omitted)', fontsize=10,
        style='italic', color='#9C27B0', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "all_roc_curves.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: all_roc_curves.png")

# ============ F1 Comparison Bar Chart ============
import pandas as pd
df = pd.DataFrame(all_metrics)
df_sorted = df.sort_values('F1-macro', ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(df_sorted['Model'], df_sorted['F1-macro'], color=colors[:len(df_sorted)], edgecolor='white')
for bar, val in zip(bars, df_sorted['F1-macro']):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=11, fontweight='bold')
ax.set_xlabel('F1-macro Score', fontsize=12)
ax.set_title('Model Comparison (F1-macro) \u2014 Dataset 2', fontsize=14, fontweight='bold')
ax.set_xlim(0, max(df_sorted['F1-macro']) * 1.08)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "model_comparison_f1.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: model_comparison_f1.png")

print("\n=== FINALIZATION COMPLETE ===")
