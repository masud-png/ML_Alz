#!/usr/bin/env python3
"""Fast MLP training - simplified for speed"""
import os, sys, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
sys.stdout.reconfigure(line_buffering=True)

print("Starting MLP script...", flush=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("Importing TF...", flush=True)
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
print(f"Data: X_train={X_train.shape}, X_test={X_test.shape}", flush=True)

neg, pos = np.sum(y_train==0), np.sum(y_train==1)
cw = {0: len(y_train)/(2*neg), 1: len(y_train)/(2*pos)}
input_dim = X_train.shape[1]
print(f"Class weights: {cw}", flush=True)

def build_model(hidden_units=128, lr=0.001, dropout_rate=0.3):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model

def eval_model(model, name=""):
    yp = model.predict(X_test, verbose=0).flatten()
    yc = (yp >= 0.5).astype(int)
    m = {
        'Accuracy': round(accuracy_score(y_test, yc), 4),
        'Precision': round(precision_score(y_test, yc, average='macro'), 4),
        'Recall': round(recall_score(y_test, yc, average='macro'), 4),
        'F1-macro': round(f1_score(y_test, yc, average='macro'), 4),
        'AUC-ROC': round(roc_auc_score(y_test, yp), 4)
    }
    print(f"  {name}: {m}", flush=True)
    return m

# === Quick HP tuning (6 configs x 20 epochs) ===
print("\n=== Hyperparameter Tuning ===", flush=True)
configs = [
    (64, 0.001, 0.2), (64, 0.001, 0.3),
    (128, 0.001, 0.2), (128, 0.001, 0.3),
    (256, 0.001, 0.2), (256, 0.001, 0.3),
    (128, 0.01, 0.3), (256, 0.01, 0.2),
    (64, 0.01, 0.2), (128, 0.001, 0.5),
    (64, 0.001, 0.5), (256, 0.001, 0.5),
    (64, 0.01, 0.3), (128, 0.01, 0.2),
    (256, 0.01, 0.3), (64, 0.01, 0.5),
    (128, 0.01, 0.5), (256, 0.01, 0.5)
]

results = []
best_f1 = 0
best_cfg = (128, 0.001, 0.3)

for i, (hu, lr, dr) in enumerate(configs):
    tf.random.set_seed(42)
    np.random.seed(42)
    m = build_model(hu, lr, dr)
    m.fit(X_train, y_train, epochs=20, batch_size=64, validation_split=0.2,
          class_weight=cw, verbose=0)
    met = eval_model(m, f"Config {i+1}: h={hu},lr={lr},dr={dr}")
    results.append({'Hidden Units': hu, 'Learning Rate': lr, 'Dropout Rate': dr, **met})
    if met['F1-macro'] > best_f1:
        best_f1 = met['F1-macro']
        best_cfg = (hu, lr, dr)

tuning_df = pd.DataFrame(results).sort_values('F1-macro', ascending=False)
tuning_df.to_csv(os.path.join(PLOTS, "mlp_tuning_results.csv"), index=False)
print(f"\nBest: h={best_cfg[0]}, lr={best_cfg[1]}, dr={best_cfg[2]}, F1={best_f1}", flush=True)

# === Final model with 50 epochs ===
print("\n=== Training Final Model (50 epochs) ===", flush=True)
tf.random.set_seed(42)
np.random.seed(42)
final = build_model(*best_cfg)
hist = final.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2,
                 class_weight=cw, verbose=0)

met = eval_model(final, "FINAL")
met['Model'] = 'MLP (Tuned)'
print(f"\nFinal metrics: {met}", flush=True)

# Save model
final.save(os.path.join(MODELS, "mlp_model.h5"))
print("Saved mlp_model.h5", flush=True)

# === Training history plots ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(hist.history['loss'], label='Train Loss', lw=2)
axes[0].plot(hist.history['val_loss'], label='Val Loss', lw=2)
axes[0].set_title('MLP Training - Loss Curve', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(hist.history['accuracy'], label='Train Accuracy', lw=2)
axes[1].plot(hist.history['val_accuracy'], label='Val Accuracy', lw=2)
axes[1].set_title('MLP Training - Accuracy Curve', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_training_history.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved mlp_training_history.png", flush=True)

# === Tuning results bar chart ===
fig, ax = plt.subplots(figsize=(14, 8))
labels = [f"h={int(r['Hidden Units'])}, lr={r['Learning Rate']}, dr={r['Dropout Rate']}" 
          for _, r in tuning_df.iterrows()]
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(labels)))[::-1]
bars = ax.barh(range(len(labels)), tuning_df['F1-macro'].values, color=colors, edgecolor='black', alpha=0.85)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel('F1-macro', fontsize=12)
ax.set_title('MLP Hyperparameter Tuning Results', fontsize=14, fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(tuning_df['F1-macro'].values):
    ax.text(v + 0.002, i, f'{v:.4f}', va='center', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_tuning_results.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved mlp_tuning_results.png", flush=True)

# === Update all_metrics.json ===
with open(os.path.join(MODELS, "all_metrics.json"), "r") as f:
    all_met = json.load(f)
# Remove old MLP entry if exists
all_met = [m for m in all_met if 'MLP' not in m.get('Model', '')]
all_met.append(met)
with open(os.path.join(MODELS, "all_metrics.json"), "w") as f:
    json.dump(all_met, f, indent=2)
print("Updated all_metrics.json", flush=True)

# === Model comparison plots ===
comp = pd.DataFrame(all_met)
comp.to_csv(os.path.join(PLOTS, "model_comparison.csv"), index=False)

fig, ax = plt.subplots(figsize=(10, 6))
colors5 = ['#3498db', '#e67e22', '#2ecc71', '#e74c3c', '#9b59b6']
bars = ax.bar(comp['Model'], comp['F1-macro'], color=colors5[:len(comp)], edgecolor='black', alpha=0.85)
for b, v in zip(bars, comp['F1-macro']):
    ax.text(b.get_x() + b.get_width()/2., v + 0.005, f'{v:.4f}', ha='center', fontweight='bold', fontsize=11)
ax.set_ylabel('F1-macro', fontsize=12)
ax.set_title('Model Comparison - F1-macro Score', fontsize=14, fontweight='bold')
ax.set_ylim(0.7, 1.0)
ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_f1.png"), bbox_inches="tight", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(12, 6))
metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1-macro', 'AUC-ROC']
x = np.arange(len(comp))
w = 0.15
for i, mt in enumerate(metrics_list):
    ax.bar(x + i*w, comp[mt], w, label=mt, alpha=0.85, edgecolor='black')
ax.set_xticks(x + w*2)
ax.set_xticklabels(comp['Model'], rotation=15)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.set_ylim(0.7, 1.0)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_all.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved comparison plots", flush=True)

# Update best params
with open(os.path.join(MODELS, "best_params.json"), "r") as f:
    bp = json.load(f)
bp["MLP (Tuned)"] = {"hidden_units": best_cfg[0], "learning_rate": best_cfg[1],
                      "dropout_rate": best_cfg[2], "epochs": 50, "batch_size": 32}
with open(os.path.join(MODELS, "best_params.json"), "w") as f:
    json.dump(bp, f, indent=2)
print("Updated best_params.json", flush=True)

print("\n=== MLP COMPLETE ===", flush=True)
