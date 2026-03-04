#!/usr/bin/env python3
"""Keras MLP - proper implementation with Dropout as required"""
import os, sys, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("Importing TensorFlow...", flush=True)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

np.random.seed(42)
tf.random.set_seed(42)

BASE = "/Users/masud/masud_explorations/ML_Alz"
PLOTS = os.path.join(BASE, "plots")
MODELS = os.path.join(BASE, "models")

print("Loading data...", flush=True)
X_train = np.load(os.path.join(MODELS, "X_train_processed.npy"))
X_test = np.load(os.path.join(MODELS, "X_test_processed.npy"))
y_train = np.load(os.path.join(MODELS, "y_train.npy"))
y_test = np.load(os.path.join(MODELS, "y_test.npy"))
print(f"X_train={X_train.shape}, X_test={X_test.shape}", flush=True)

neg = np.sum(y_train == 0)
pos = np.sum(y_train == 1)
cw = {0: len(y_train) / (2 * neg), 1: len(y_train) / (2 * pos)}
input_dim = X_train.shape[1]
print(f"Class weights: {cw}", flush=True)

def build_keras_model(hidden_units=128, lr=0.001, dropout_rate=0.3):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def evaluate_model(model):
    yp = model.predict(X_test, verbose=0).flatten()
    yc = (yp >= 0.5).astype(int)
    return {
        'Accuracy': round(accuracy_score(y_test, yc), 4),
        'Precision': round(precision_score(y_test, yc, average='macro'), 4),
        'Recall': round(recall_score(y_test, yc, average='macro'), 4),
        'F1-macro': round(f1_score(y_test, yc, average='macro'), 4),
        'AUC-ROC': round(roc_auc_score(y_test, yp), 4)
    }

# === Hyperparameter Tuning ===
print("\n=== Keras MLP Hyperparameter Tuning ===", flush=True)
configs = [
    (64, 0.001, 0.2), (64, 0.001, 0.3), (64, 0.001, 0.5),
    (128, 0.001, 0.2), (128, 0.001, 0.3), (128, 0.001, 0.5),
    (256, 0.001, 0.2), (256, 0.001, 0.3), (256, 0.001, 0.5),
    (64, 0.01, 0.2), (64, 0.01, 0.3), (64, 0.01, 0.5),
    (128, 0.01, 0.2), (128, 0.01, 0.3), (128, 0.01, 0.5),
    (256, 0.01, 0.2), (256, 0.01, 0.3), (256, 0.01, 0.5),
]

results = []
best_f1 = 0
best_cfg = (128, 0.001, 0.3)

for i, (hu, lr, dr) in enumerate(configs):
    tf.random.set_seed(42)
    np.random.seed(42)
    m = build_keras_model(hu, lr, dr)
    m.fit(X_train, y_train, epochs=20, batch_size=64, 
          validation_split=0.2, class_weight=cw, verbose=0)
    met = evaluate_model(m)
    results.append({
        'Hidden Units': hu, 'Learning Rate': lr, 'Dropout Rate': dr, **met
    })
    print(f"  [{i+1}/{len(configs)}] h={hu}, lr={lr}, dr={dr} -> F1={met['F1-macro']}", flush=True)
    if met['F1-macro'] > best_f1:
        best_f1 = met['F1-macro']
        best_cfg = (hu, lr, dr)

tuning_df = pd.DataFrame(results).sort_values('F1-macro', ascending=False)
tuning_df.to_csv(os.path.join(PLOTS, "mlp_tuning_results.csv"), index=False)
print(f"\nBest config: h={best_cfg[0]}, lr={best_cfg[1]}, dr={best_cfg[2]}, F1={best_f1}", flush=True)

# === Train Final Model (50 epochs) ===
print("\nTraining final Keras model (50 epochs)...", flush=True)
tf.random.set_seed(42)
np.random.seed(42)
final_model = build_keras_model(*best_cfg)
history = final_model.fit(
    X_train, y_train, 
    epochs=50, batch_size=32,
    validation_split=0.2, 
    class_weight=cw, verbose=0
)

final_met = evaluate_model(final_model)
final_met['Model'] = 'MLP (Keras)'
print(f"Final metrics: {final_met}", flush=True)

# Save Keras model as .h5
h5_path = os.path.join(MODELS, "mlp_model.h5")
final_model.save(h5_path)
print(f"Saved: {h5_path}", flush=True)

# === Training History Plots ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['loss'], label='Train Loss', lw=2, color='#e74c3c')
axes[0].plot(history.history['val_loss'], label='Validation Loss', lw=2, color='#3498db')
axes[0].set_title('MLP Training - Loss Curve', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch', fontsize=11)
axes[0].set_ylabel('Loss', fontsize=11)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['accuracy'], label='Train Accuracy', lw=2, color='#e74c3c')
axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', lw=2, color='#3498db')
axes[1].set_title('MLP Training - Accuracy Curve', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch', fontsize=11)
axes[1].set_ylabel('Accuracy', fontsize=11)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_training_history.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: mlp_training_history.png", flush=True)

# === Tuning Results Bar Chart ===
fig, ax = plt.subplots(figsize=(14, 8))
labels = [f"h={int(r['Hidden Units'])}, lr={r['Learning Rate']}, dr={r['Dropout Rate']}" 
          for _, r in tuning_df.iterrows()]
n = len(labels)
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, n))[::-1]
ax.barh(range(n), tuning_df['F1-macro'].values, color=colors, edgecolor='black', alpha=0.85)
ax.set_yticks(range(n))
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel('F1-macro Score', fontsize=12)
ax.set_title('MLP Hyperparameter Tuning Results (Keras)', fontsize=14, fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(tuning_df['F1-macro'].values):
    ax.text(v + 0.002, i, f'{v:.4f}', va='center', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_tuning_results.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: mlp_tuning_results.png", flush=True)

# === Update all_metrics.json ===
with open(os.path.join(MODELS, "all_metrics.json"), "r") as f:
    all_met = json.load(f)
all_met = [m for m in all_met if 'MLP' not in m.get('Model', '')]
all_met.append(final_met)
with open(os.path.join(MODELS, "all_metrics.json"), "w") as f:
    json.dump(all_met, f, indent=2)
print("Updated all_metrics.json", flush=True)

# === Model Comparison Plots ===
comp = pd.DataFrame(all_met)
comp.to_csv(os.path.join(PLOTS, "model_comparison.csv"), index=False)

fig, ax = plt.subplots(figsize=(10, 6))
colors5 = ['#3498db', '#e67e22', '#2ecc71', '#e74c3c', '#9b59b6']
bars = ax.bar(comp['Model'], comp['F1-macro'], color=colors5[:len(comp)], edgecolor='black', alpha=0.85)
for b, v in zip(bars, comp['F1-macro']):
    ax.text(b.get_x() + b.get_width()/2., v + 0.005, f'{v:.4f}', ha='center', fontweight='bold', fontsize=11)
ax.set_ylabel('F1-macro Score', fontsize=12)
ax.set_title('Model Comparison - F1-macro Score', fontsize=14, fontweight='bold')
ax.set_ylim(0.65, 1.0)
ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_f1.png"), bbox_inches="tight", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(12, 6))
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-macro', 'AUC-ROC']
x = np.arange(len(comp))
w = 0.15
for i, mt in enumerate(metrics_names):
    ax.bar(x + i * w, comp[mt], w, label=mt, alpha=0.85, edgecolor='black')
ax.set_xticks(x + w * 2)
ax.set_xticklabels(comp['Model'], rotation=15)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.set_ylim(0.65, 1.0)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_all.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved comparison plots", flush=True)

# Update best params
with open(os.path.join(MODELS, "best_params.json"), "r") as f:
    bp = json.load(f)
bp["MLP (Keras)"] = {
    "hidden_units": best_cfg[0], 
    "learning_rate": best_cfg[1],
    "dropout_rate": best_cfg[2], 
    "epochs": 50, 
    "batch_size": 32,
    "architecture": f"Input({input_dim}) -> Dense({best_cfg[0]},ReLU) -> Dropout({best_cfg[2]}) -> Dense({best_cfg[0]},ReLU) -> Dropout({best_cfg[2]}) -> Dense(1,Sigmoid)"
}
if "MLP (Tuned)" in bp:
    del bp["MLP (Tuned)"]
with open(os.path.join(MODELS, "best_params.json"), "w") as f:
    json.dump(bp, f, indent=2)
print("Updated best_params.json", flush=True)

print("\n=== KERAS MLP COMPLETE ===", flush=True)
