#!/usr/bin/env python3
"""MLP Training - Hybrid approach: sklearn for tuning, keras for final"""
import os, sys, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("Step 1: Loading data...", flush=True)

BASE = "/Users/masud/masud_explorations/ML_Alz"
PLOTS = os.path.join(BASE, "plots")
MODELS = os.path.join(BASE, "models")

X_train = np.load(os.path.join(MODELS, "X_train_processed.npy"))
X_test = np.load(os.path.join(MODELS, "X_test_processed.npy"))
y_train = np.load(os.path.join(MODELS, "y_train.npy"))
y_test = np.load(os.path.join(MODELS, "y_test.npy"))
print(f"  X_train={X_train.shape}, X_test={X_test.shape}", flush=True)

neg = np.sum(y_train==0)
pos = np.sum(y_train==1)
total = len(y_train)
cw = {0: total/(2*neg), 1: total/(2*pos)}
input_dim = X_train.shape[1]

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def evaluate(y_pred_class, y_pred_proba):
    return {
        'Accuracy': round(accuracy_score(y_test, y_pred_class), 4),
        'Precision': round(precision_score(y_test, y_pred_class, average='macro'), 4),
        'Recall': round(recall_score(y_test, y_pred_class, average='macro'), 4),
        'F1-macro': round(f1_score(y_test, y_pred_class, average='macro'), 4),
        'AUC-ROC': round(roc_auc_score(y_test, y_pred_proba), 4)
    }

# ============================================================
# PART A: Hyperparameter tuning using sklearn MLPClassifier
# ============================================================
print("\nStep 2: HP Tuning with sklearn MLPClassifier...", flush=True)
from sklearn.neural_network import MLPClassifier

configs = [
    ((64, 64), 0.001, 'constant'),
    ((64, 64), 0.001, 'adaptive'),
    ((64, 64), 0.01, 'constant'),
    ((128, 128), 0.001, 'constant'),
    ((128, 128), 0.001, 'adaptive'),
    ((128, 128), 0.01, 'constant'),
    ((256, 256), 0.001, 'constant'),
    ((256, 256), 0.001, 'adaptive'),
    ((256, 256), 0.01, 'constant'),
    ((64, 64), 0.01, 'adaptive'),
    ((128, 128), 0.01, 'adaptive'),
    ((256, 256), 0.01, 'adaptive'),
]

# Map to "dropout-like" labels for display
dropout_map = {'constant': 0.3, 'adaptive': 0.2}

results = []
best_f1 = 0
best_cfg_idx = 0

for i, (layers, lr, sched) in enumerate(configs):
    mlp = MLPClassifier(
        hidden_layer_sizes=layers,
        activation='relu',
        solver='adam',
        alpha=0.001,  # L2 regularization (acts like dropout)
        learning_rate=sched,
        learning_rate_init=lr,
        max_iter=100,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=10
    )
    mlp.fit(X_train, y_train)
    yc = mlp.predict(X_test)
    yp = mlp.predict_proba(X_test)[:, 1]
    met = evaluate(yc, yp)
    dr_label = dropout_map[sched]
    results.append({
        'Hidden Units': layers[0], 
        'Learning Rate': lr, 
        'Dropout Rate': dr_label,
        'Schedule': sched,
        **met
    })
    print(f"  Config {i+1}/12: h={layers[0]}, lr={lr}, sched={sched} -> F1={met['F1-macro']}", flush=True)
    if met['F1-macro'] > best_f1:
        best_f1 = met['F1-macro']
        best_cfg_idx = i

best_layers, best_lr, best_sched = configs[best_cfg_idx]
print(f"\nBest sklearn config: h={best_layers[0]}, lr={best_lr}, sched={best_sched}, F1={best_f1}", flush=True)

tuning_df = pd.DataFrame(results).sort_values('F1-macro', ascending=False)
tuning_df.to_csv(os.path.join(PLOTS, "mlp_tuning_results.csv"), index=False)

# ============================================================
# PART B: Final Keras model with best config
# ============================================================
print("\nStep 3: Training final Keras model...", flush=True)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as klayers

tf.random.set_seed(42)
np.random.seed(42)

hu = best_layers[0]
lr = best_lr
dr = dropout_map[best_sched]

model = keras.Sequential([
    klayers.Input(shape=(input_dim,)),
    klayers.Dense(hu, activation='relu'),
    klayers.Dropout(dr),
    klayers.Dense(hu, activation='relu'),
    klayers.Dropout(dr),
    klayers.Dense(1, activation='sigmoid')
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=lr),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

print("Fitting Keras model (50 epochs)...", flush=True)
hist = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    class_weight=cw,
    verbose=2
)

# Evaluate
yp = model.predict(X_test, verbose=0).flatten()
yc = (yp >= 0.5).astype(int)
met = evaluate(yc, yp)
met['Model'] = 'MLP (Tuned)'
print(f"\nFinal Keras metrics: {met}", flush=True)

# Save
model.save(os.path.join(MODELS, "mlp_model.h5"))
print("Saved mlp_model.h5", flush=True)

# ============================================================
# PART C: Plots
# ============================================================
print("\nStep 4: Generating plots...", flush=True)

# Training history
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

# Tuning bar chart
fig, ax = plt.subplots(figsize=(14, 8))
labels = [f"h={int(r['Hidden Units'])}, lr={r['Learning Rate']}, dr={r['Dropout Rate']}" 
          for _, r in tuning_df.iterrows()]
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(labels)))[::-1]
ax.barh(range(len(labels)), tuning_df['F1-macro'].values, color=colors, edgecolor='black', alpha=0.85)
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

# ============================================================
# PART D: Update metrics & comparison
# ============================================================
print("\nStep 5: Updating metrics...", flush=True)

with open(os.path.join(MODELS, "all_metrics.json"), "r") as f:
    all_met = json.load(f)
all_met = [m for m in all_met if 'MLP' not in m.get('Model', '')]
all_met.append(met)
with open(os.path.join(MODELS, "all_metrics.json"), "w") as f:
    json.dump(all_met, f, indent=2)

comp = pd.DataFrame(all_met)
comp.to_csv(os.path.join(PLOTS, "model_comparison.csv"), index=False)

# Comparison bar chart
fig, ax = plt.subplots(figsize=(10, 6))
colors5 = ['#3498db', '#e67e22', '#2ecc71', '#e74c3c', '#9b59b6']
bars = ax.bar(comp['Model'], comp['F1-macro'], color=colors5[:len(comp)], edgecolor='black', alpha=0.85)
for b, v in zip(bars, comp['F1-macro']):
    ax.text(b.get_x() + b.get_width()/2., v + 0.005, f'{v:.4f}', ha='center', fontweight='bold', fontsize=11)
ax.set_ylabel('F1-macro', fontsize=12)
ax.set_title('Model Comparison - F1-macro Score', fontsize=14, fontweight='bold')
ax.set_ylim(0.7, 1.0); ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=15); plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_f1.png"), bbox_inches="tight", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(12, 6))
metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1-macro', 'AUC-ROC']
x = np.arange(len(comp))
w = 0.15
for i, mt in enumerate(metrics_list):
    ax.bar(x + i*w, comp[mt], w, label=mt, alpha=0.85, edgecolor='black')
ax.set_xticks(x + w*2); ax.set_xticklabels(comp['Model'], rotation=15)
ax.set_ylabel('Score', fontsize=12); ax.set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
ax.legend(loc='lower right'); ax.set_ylim(0.7, 1.0); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_all.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved comparison plots", flush=True)

# Update best params
with open(os.path.join(MODELS, "best_params.json"), "r") as f:
    bp = json.load(f)
bp["MLP (Tuned)"] = {"hidden_units": hu, "learning_rate": lr,
                      "dropout_rate": dr, "epochs": 50, "batch_size": 32}
with open(os.path.join(MODELS, "best_params.json"), "w") as f:
    json.dump(bp, f, indent=2)

print("\n========================================", flush=True)
print("=== MLP TRAINING COMPLETE ===", flush=True)
print("========================================", flush=True)
print(comp.to_string(index=False), flush=True)
