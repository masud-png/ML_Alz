#!/usr/bin/env python3
"""Standalone Keras MLP training for Dataset 2 — with TF threading fix."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '4'

import sys
import numpy as np
import json
import joblib

# Force flush on all prints
import functools
print = functools.partial(print, flush=True)

print("Loading data...")
MODELS_DIR = "/Users/masud/masud_explorations/ML_Alz/models_d2"
PLOTS_DIR = "/Users/masud/masud_explorations/ML_Alz/plots_d2"

X_train = np.load(os.path.join(MODELS_DIR, "X_train_processed.npy"))
X_test = np.load(os.path.join(MODELS_DIR, "X_test_processed.npy"))
y_train = np.load(os.path.join(MODELS_DIR, "y_train.npy"))
y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))

with open(os.path.join(MODELS_DIR, "data_info.json")) as f:
    data_info = json.load(f)

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# Compute class weights
from collections import Counter
counts = Counter(y_train)
total = len(y_train)
class_weight = {0: total / (2 * counts[0]), 1: total / (2 * counts[1])}
print(f"Class weights: {class_weight}")

# Import TF/Keras AFTER setting env vars
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow import keras
from tensorflow.keras import layers, callbacks
print(f"TensorFlow {tf.__version__} loaded")

input_dim = X_train.shape[1]
print(f"Input dim: {input_dim}")

# ============ TUNING on 10K subsample ============
print("\n--- MLP Tuning (18 configs on 10K subsample) ---")
np.random.seed(42)
idx = np.random.choice(len(X_train), size=min(10000, len(X_train)), replace=False)
X_sub, y_sub = X_train[idx], y_train[idx]

from sklearn.model_selection import train_test_split
X_t, X_v, y_t, y_v = train_test_split(X_sub, y_sub, test_size=0.2, random_state=42, stratify=y_sub)

hidden_sizes = [64, 128, 256]
learning_rates = [0.001, 0.0005]
dropout_rates = [0.2, 0.3, 0.4]

from sklearn.metrics import f1_score
results = []
best_f1 = 0
best_cfg = None

for h in hidden_sizes:
    for lr in learning_rates:
        for dr in dropout_rates:
            model = keras.Sequential([
                layers.Dense(h, activation='relu', input_shape=(input_dim,)),
                layers.Dropout(dr),
                layers.Dense(h // 2, activation='relu'),
                layers.Dropout(dr),
                layers.Dense(1, activation='sigmoid')
            ])
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=lr),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            model.fit(
                X_t, y_t,
                epochs=30,
                batch_size=256,
                validation_data=(X_v, y_v),
                class_weight=class_weight,
                verbose=0
            )
            y_pred = (model.predict(X_v, verbose=0) > 0.5).astype(int).ravel()
            f1 = f1_score(y_v, y_pred, average='macro')
            cfg = {'hidden': h, 'lr': lr, 'dropout': dr, 'f1': round(f1, 4)}
            results.append(cfg)
            print(f"  h={h}, lr={lr}, dr={dr} -> F1={f1:.4f}")
            if f1 > best_f1:
                best_f1 = f1
                best_cfg = (h, lr, dr)

print(f"\nBest config: h={best_cfg[0]}, lr={best_cfg[1]}, dr={best_cfg[2]} -> F1={best_f1:.4f}")

# Save tuning results
import csv
with open(os.path.join(PLOTS_DIR, "mlp_tuning_results.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["hidden", "lr", "dropout", "f1"])
    writer.writeheader()
    writer.writerows(results)

# ============ FINAL TRAINING on full data ============
print("\n--- Final MLP Training (full data, 50 epochs) ---")
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

h, lr, dr = best_cfg
final_model = keras.Sequential([
    layers.Dense(h, activation='relu', input_shape=(input_dim,)),
    layers.Dropout(dr),
    layers.Dense(h // 2, activation='relu'),
    layers.Dropout(dr),
    layers.Dense(1, activation='sigmoid')
])
final_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=lr),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

early_stop = callbacks.EarlyStopping(
    monitor='val_loss', patience=5, restore_best_weights=True
)

history = final_model.fit(
    X_tr, y_tr,
    epochs=50,
    batch_size=256,
    validation_data=(X_val, y_val),
    class_weight=class_weight,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
y_pred_prob = final_model.predict(X_test, verbose=0).ravel()
y_pred = (y_pred_prob > 0.5).astype(int)

mlp_metrics = {
    'accuracy': round(accuracy_score(y_test, y_pred), 4),
    'precision': round(precision_score(y_test, y_pred, average='macro'), 4),
    'recall': round(recall_score(y_test, y_pred, average='macro'), 4),
    'f1': round(f1_score(y_test, y_pred, average='macro'), 4),
    'auc': round(roc_auc_score(y_test, y_pred_prob), 4)
}
print(f"\nMLP Test Metrics: {mlp_metrics}")

# Save model
final_model.save(os.path.join(MODELS_DIR, "mlp_model.keras"))
print("Saved: mlp_model.keras")

# Save as joblib wrapper for consistency with D1
from sklearn.base import BaseEstimator, ClassifierMixin
class KerasWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, model_path):
        self.model_path = model_path
    def predict_proba(self, X):
        model = keras.models.load_model(self.model_path)
        p1 = model.predict(X, verbose=0).ravel()
        return np.column_stack([1 - p1, p1])
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

wrapper = KerasWrapper(os.path.join(MODELS_DIR, "mlp_model.keras"))
joblib.dump(wrapper, os.path.join(MODELS_DIR, "mlp_model.joblib"))
print("Saved: mlp_model.joblib")

# Save training history
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history['loss'], label='Train Loss')
axes[0].plot(history.history['val_loss'], label='Val Loss')
axes[0].set_title('MLP Training Loss — Dataset 2')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[1].plot(history.history['accuracy'], label='Train Acc')
axes[1].plot(history.history['val_accuracy'], label='Val Acc')
axes[1].set_title('MLP Training Accuracy — Dataset 2')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "mlp_training_history.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: mlp_training_history.png")

# Save tuning heatmap
fig, ax = plt.subplots(figsize=(10, 6))
import pandas as pd
df = pd.DataFrame(results)
for lr_val in df['lr'].unique():
    subset = df[df['lr'] == lr_val]
    ax.scatter(subset['hidden'].astype(str) + '_dr' + subset['dropout'].astype(str),
               subset['f1'], label=f'lr={lr_val}', s=80)
ax.set_xlabel('Config (hidden_dropout)')
ax.set_ylabel('F1-macro')
ax.set_title('MLP Hyperparameter Tuning — Dataset 2')
ax.legend()
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "mlp_tuning_results.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: mlp_tuning_results.png")

# Save MLP metrics and best params for finalization script
mlp_output = {
    'metrics': mlp_metrics,
    'best_config': {'hidden': best_cfg[0], 'lr': best_cfg[1], 'dropout': best_cfg[2]},
    'stopped_epoch': len(history.history['loss'])
}
with open(os.path.join(MODELS_DIR, "mlp_output.json"), "w") as f:
    json.dump(mlp_output, f, indent=2)

print("\n=== MLP TRAINING COMPLETE ===")
