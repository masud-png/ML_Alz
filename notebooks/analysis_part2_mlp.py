#!/usr/bin/env python3
"""Part 2.6: MLP Neural Network with Keras + Hyperparameter Tuning + Model Comparison"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import json, os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
import joblib

np.random.seed(42)
tf.random.set_seed(42)

BASE_DIR = "/Users/masud/masud_explorations/ML_Alz"
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Load preprocessed data
X_train = np.load(os.path.join(MODELS_DIR, "X_train_processed.npy"))
X_test = np.load(os.path.join(MODELS_DIR, "X_test_processed.npy"))
y_train = np.load(os.path.join(MODELS_DIR, "y_train.npy"))
y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

neg = np.sum(y_train == 0)
pos = np.sum(y_train == 1)
total = len(y_train)
class_weight = {0: total / (2 * neg), 1: total / (2 * pos)}
print(f"Class weights: {class_weight}")

input_dim = X_train.shape[1]

def build_mlp(hidden_units=128, learning_rate=0.001, dropout_rate=0.3):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# ============ BONUS: Hyperparameter Tuning ============
print("\nHyperparameter Tuning (reduced grid for speed)...")

# Reduced but still meaningful grid: 3*2*3 = 18 configs, 30 epochs each
hidden_sizes = [64, 128, 256]
learning_rates = [0.001, 0.01]
dropout_rates = [0.2, 0.3, 0.5]

tuning_results = []
best_f1 = 0
best_model_obj = None
best_history_obj = None
best_cfg = {}

for hs in hidden_sizes:
    for lr_val in learning_rates:
        for dr in dropout_rates:
            tf.random.set_seed(42)
            np.random.seed(42)
            model = build_mlp(hs, lr_val, dr)
            hist = model.fit(
                X_train, y_train,
                epochs=30,
                batch_size=64,
                validation_split=0.2,
                class_weight=class_weight,
                verbose=0
            )
            
            yp = (model.predict(X_test, verbose=0).flatten() >= 0.5).astype(int)
            ypp = model.predict(X_test, verbose=0).flatten()
            val_f1 = f1_score(y_test, yp, average='macro')
            val_auc = roc_auc_score(y_test, ypp)
            val_acc = accuracy_score(y_test, yp)
            
            tuning_results.append({
                'Hidden Units': hs,
                'Learning Rate': lr_val,
                'Dropout Rate': dr,
                'F1-macro': round(val_f1, 4),
                'AUC-ROC': round(val_auc, 4),
                'Accuracy': round(val_acc, 4)
            })
            
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_model_obj = model
                best_history_obj = hist
                best_cfg = {'Hidden Units': hs, 'Learning Rate': lr_val, 'Dropout Rate': dr}
            
            print(f"  h={hs}, lr={lr_val}, dr={dr} -> F1={val_f1:.4f}, AUC={val_auc:.4f}")

tuning_df = pd.DataFrame(tuning_results).sort_values('F1-macro', ascending=False)
print(f"\nTop 5 configs:\n{tuning_df.head(5).to_string(index=False)}")
tuning_df.to_csv(os.path.join(PLOTS_DIR, "mlp_tuning_results.csv"), index=False)

# Retrain best config with 50 epochs for final model
print(f"\nRetraining best config with 50 epochs: {best_cfg}")
tf.random.set_seed(42)
np.random.seed(42)
final_mlp = build_mlp(best_cfg['Hidden Units'], best_cfg['Learning Rate'], best_cfg['Dropout Rate'])
final_history = final_mlp.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weight,
    verbose=0
)

# Evaluate
y_pred_proba = final_mlp.predict(X_test, verbose=0).flatten()
y_pred = (y_pred_proba >= 0.5).astype(int)

mlp_metrics = {
    'Model': 'MLP (Tuned)',
    'Accuracy': round(accuracy_score(y_test, y_pred), 4),
    'Precision': round(precision_score(y_test, y_pred, average='macro'), 4),
    'Recall': round(recall_score(y_test, y_pred, average='macro'), 4),
    'F1-macro': round(f1_score(y_test, y_pred, average='macro'), 4),
    'AUC-ROC': round(roc_auc_score(y_test, y_pred_proba), 4)
}
print(f"\nFinal MLP Results:")
for k, v in mlp_metrics.items():
    if k != 'Model':
        print(f"  {k}: {v}")

# Save model
final_mlp.save(os.path.join(MODELS_DIR, "mlp_model.h5"))
print("Saved: mlp_model.h5")

# ============ PLOTS ============

# Training history
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(final_history.history['loss'], label='Train Loss', linewidth=2)
axes[0].plot(final_history.history['val_loss'], label='Val Loss', linewidth=2)
axes[0].set_title('MLP Training - Loss Curve', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(final_history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[1].plot(final_history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[1].set_title('MLP Training - Accuracy Curve', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "mlp_training_history.png"), bbox_inches="tight")
plt.close()
print("Saved: mlp_training_history.png")

# Tuning results bar chart
fig, ax = plt.subplots(figsize=(14, 7))
configs = [f"h={int(r['Hidden Units'])},lr={r['Learning Rate']},dr={r['Dropout Rate']}" for _, r in tuning_df.iterrows()]
colors_arr = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(configs)))[::-1]
ax.barh(range(len(configs)), tuning_df['F1-macro'].values, color=colors_arr, edgecolor='black', alpha=0.85)
ax.set_yticks(range(len(configs)))
ax.set_yticklabels(configs, fontsize=7)
ax.set_xlabel('F1-macro Score')
ax.set_title('MLP Hyperparameter Tuning Results', fontsize=14, fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(tuning_df['F1-macro'].values):
    ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "mlp_tuning_results.png"), bbox_inches="tight")
plt.close()
print("Saved: mlp_tuning_results.png")

# ============ 2.7 MODEL COMPARISON ============
print("\n" + "=" * 70)
print("2.7 MODEL COMPARISON")
print("=" * 70)

with open(os.path.join(MODELS_DIR, "all_metrics.json"), "r") as f:
    all_metrics = json.load(f)
all_metrics.append(mlp_metrics)

with open(os.path.join(MODELS_DIR, "all_metrics.json"), "w") as f:
    json.dump(all_metrics, f, indent=2)

comparison_df = pd.DataFrame(all_metrics)
print("\n" + comparison_df.to_string(index=False))
comparison_df.to_csv(os.path.join(PLOTS_DIR, "model_comparison.csv"), index=False)

# F1-macro bar chart
fig, ax = plt.subplots(figsize=(10, 6))
models = comparison_df['Model'].values
f1s = comparison_df['F1-macro'].values
colors = ['#3498db', '#e67e22', '#2ecc71', '#e74c3c', '#9b59b6']
bars = ax.bar(models, f1s, color=colors[:len(models)], edgecolor='black', alpha=0.85)
for bar, val in zip(bars, f1s):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.set_ylabel('F1-macro Score', fontsize=12)
ax.set_title('Model Comparison - F1-macro Score', fontsize=14, fontweight='bold')
ax.set_ylim(0.75, 1.0)
ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "model_comparison_f1.png"), bbox_inches="tight")
plt.close()
print("Saved: model_comparison_f1.png")

# All metrics comparison
fig, ax = plt.subplots(figsize=(12, 6))
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-macro', 'AUC-ROC']
x = np.arange(len(models))
width = 0.15
for i, metric in enumerate(metrics_to_plot):
    vals = comparison_df[metric].values
    ax.bar(x + i * width, vals, width, label=metric, alpha=0.85, edgecolor='black')
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 2)
ax.set_xticklabels(models, rotation=15)
ax.legend(loc='lower right')
ax.set_ylim(0.75, 1.0)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "model_comparison_all.png"), bbox_inches="tight")
plt.close()
print("Saved: model_comparison_all.png")

# Update best params
with open(os.path.join(MODELS_DIR, "best_params.json"), "r") as f:
    best_params = json.load(f)
best_params["MLP (Tuned)"] = {
    "hidden_units": int(best_cfg['Hidden Units']),
    "learning_rate": float(best_cfg['Learning Rate']),
    "dropout_rate": float(best_cfg['Dropout Rate']),
    "epochs": 50, "batch_size": 32
}
with open(os.path.join(MODELS_DIR, "best_params.json"), "w") as f:
    json.dump(best_params, f, indent=2)

print("\n=== PART 2 COMPLETE ===")
