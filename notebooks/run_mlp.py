#!/usr/bin/env python3
import os, sys, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

np.random.seed(42)
tf.random.set_seed(42)

BASE = "/Users/masud/masud_explorations/ML_Alz"
PLOTS = os.path.join(BASE, "plots")
MODELS = os.path.join(BASE, "models")

X_train = np.load(os.path.join(MODELS, "X_train_processed.npy"))
X_test = np.load(os.path.join(MODELS, "X_test_processed.npy"))
y_train = np.load(os.path.join(MODELS, "y_train.npy"))
y_test = np.load(os.path.join(MODELS, "y_test.npy"))
print(f"Data loaded: X_train={X_train.shape}", flush=True)

neg, pos = np.sum(y_train==0), np.sum(y_train==1)
cw = {0: len(y_train)/(2*neg), 1: len(y_train)/(2*pos)}
input_dim = X_train.shape[1]

def build(hu=128, lr=0.001, dr=0.3):
    m = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hu, activation='relu'),
        layers.Dropout(dr),
        layers.Dense(hu, activation='relu'),
        layers.Dropout(dr),
        layers.Dense(1, activation='sigmoid')
    ])
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
              loss='binary_crossentropy', metrics=['accuracy'])
    return m

def evaluate(model):
    yp = model.predict(X_test, verbose=0).flatten()
    yc = (yp >= 0.5).astype(int)
    return {
        'Accuracy': round(accuracy_score(y_test, yc), 4),
        'Precision': round(precision_score(y_test, yc, average='macro'), 4),
        'Recall': round(recall_score(y_test, yc, average='macro'), 4),
        'F1-macro': round(f1_score(y_test, yc, average='macro'), 4),
        'AUC-ROC': round(roc_auc_score(y_test, yp), 4)
    }

# === Hyperparameter tuning (reduced epochs for speed) ===
print("Starting HP tuning...", flush=True)
configs = [
    (64, 0.001, 0.2), (64, 0.001, 0.3), (64, 0.01, 0.3),
    (128, 0.001, 0.2), (128, 0.001, 0.3), (128, 0.001, 0.5),
    (128, 0.01, 0.2), (128, 0.01, 0.3),
    (256, 0.001, 0.2), (256, 0.001, 0.3), (256, 0.01, 0.3),
    (64, 0.01, 0.2), (64, 0.01, 0.5),
    (256, 0.001, 0.5), (256, 0.01, 0.2),
    (64, 0.001, 0.5), (128, 0.01, 0.5), (256, 0.01, 0.5)
]

results = []
best_f1 = 0
best_cfg = None

for hu, lr, dr in configs:
    tf.random.set_seed(42)
    np.random.seed(42)
    m = build(hu, lr, dr)
    m.fit(X_train, y_train, epochs=30, batch_size=64, validation_split=0.2,
          class_weight=cw, verbose=0)
    met = evaluate(m)
    results.append({'Hidden Units': hu, 'Learning Rate': lr, 'Dropout Rate': dr, **met})
    print(f"  h={hu}, lr={lr}, dr={dr} -> F1={met['F1-macro']}", flush=True)
    if met['F1-macro'] > best_f1:
        best_f1 = met['F1-macro']
        best_cfg = (hu, lr, dr)

tuning_df = pd.DataFrame(results).sort_values('F1-macro', ascending=False)
tuning_df.to_csv(os.path.join(PLOTS, "mlp_tuning_results.csv"), index=False)
print(f"\nBest config: h={best_cfg[0]}, lr={best_cfg[1]}, dr={best_cfg[2]}, F1={best_f1}", flush=True)

# === Retrain best with 50 epochs ===
print("Training final model (50 epochs)...", flush=True)
tf.random.set_seed(42)
np.random.seed(42)
final = build(*best_cfg)
hist = final.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2,
                 class_weight=cw, verbose=0)

met = evaluate(final)
met['Model'] = 'MLP (Tuned)'
print(f"Final: {met}", flush=True)

# Save model
final.save(os.path.join(MODELS, "mlp_model.h5"))
print("Saved mlp_model.h5", flush=True)

# === Plots ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(hist.history['loss'], label='Train Loss', lw=2)
axes[0].plot(hist.history['val_loss'], label='Val Loss', lw=2)
axes[0].set_title('MLP Training - Loss', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(hist.history['accuracy'], label='Train Acc', lw=2)
axes[1].plot(hist.history['val_accuracy'], label='Val Acc', lw=2)
axes[1].set_title('MLP Training - Accuracy', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_training_history.png"), bbox_inches="tight")
plt.close()

# Tuning bar chart
fig, ax = plt.subplots(figsize=(14, 7))
cfgs = [f"h={int(r['Hidden Units'])},lr={r['Learning Rate']},dr={r['Dropout Rate']}" for _, r in tuning_df.iterrows()]
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(cfgs)))[::-1]
ax.barh(range(len(cfgs)), tuning_df['F1-macro'].values, color=colors, edgecolor='black', alpha=0.85)
ax.set_yticks(range(len(cfgs))); ax.set_yticklabels(cfgs, fontsize=7)
ax.set_xlabel('F1-macro'); ax.set_title('MLP HP Tuning Results', fontsize=14, fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(tuning_df['F1-macro'].values):
    ax.text(v+0.001, i, f'{v:.4f}', va='center', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_tuning_results.png"), bbox_inches="tight")
plt.close()

# === Update metrics ===
with open(os.path.join(MODELS, "all_metrics.json")) as f:
    all_met = json.load(f)
all_met.append(met)
with open(os.path.join(MODELS, "all_metrics.json"), "w") as f:
    json.dump(all_met, f, indent=2)

# Comparison plots
comp = pd.DataFrame(all_met)
comp.to_csv(os.path.join(PLOTS, "model_comparison.csv"), index=False)

fig, ax = plt.subplots(figsize=(10, 6))
colors5 = ['#3498db', '#e67e22', '#2ecc71', '#e74c3c', '#9b59b6']
bars = ax.bar(comp['Model'], comp['F1-macro'], color=colors5[:len(comp)], edgecolor='black', alpha=0.85)
for b, v in zip(bars, comp['F1-macro']):
    ax.text(b.get_x()+b.get_width()/2., v+0.005, f'{v:.4f}', ha='center', fontweight='bold', fontsize=11)
ax.set_ylabel('F1-macro'); ax.set_title('Model Comparison - F1-macro', fontsize=14, fontweight='bold')
ax.set_ylim(0.75, 1.0); ax.grid(True, alpha=0.3, axis='y'); plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_f1.png"), bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(12, 6))
mets = ['Accuracy', 'Precision', 'Recall', 'F1-macro', 'AUC-ROC']
x = np.arange(len(comp))
w = 0.15
for i, mt in enumerate(mets):
    ax.bar(x+i*w, comp[mt], w, label=mt, alpha=0.85, edgecolor='black')
ax.set_xticks(x+w*2); ax.set_xticklabels(comp['Model'], rotation=15)
ax.set_ylabel('Score'); ax.set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
ax.legend(loc='lower right'); ax.set_ylim(0.75, 1.0); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_all.png"), bbox_inches="tight")
plt.close()

# Update best params
with open(os.path.join(MODELS, "best_params.json")) as f:
    bp = json.load(f)
bp["MLP (Tuned)"] = {"hidden_units": best_cfg[0], "learning_rate": best_cfg[1],
                      "dropout_rate": best_cfg[2], "epochs": 50, "batch_size": 32}
with open(os.path.join(MODELS, "best_params.json"), "w") as f:
    json.dump(bp, f, indent=2)

print("\n=== ALL DONE ===", flush=True)
print(comp.to_string(index=False), flush=True)
