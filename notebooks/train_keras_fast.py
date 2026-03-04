#!/usr/bin/env python3
"""Train a single Keras MLP — no tuning loop, just build and train."""
import os, json, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, auc)

BASE = "/Users/masud/masud_explorations/ML_Alz"
MODELS = os.path.join(BASE, "models")
PLOTS = os.path.join(BASE, "plots")

# Load preprocessed data (already has corrected OHE for Ethnicity)
X_train = np.load(os.path.join(MODELS, "X_train_processed.npy"))
X_test = np.load(os.path.join(MODELS, "X_test_processed.npy"))
y_train = np.load(os.path.join(MODELS, "y_train.npy"))
y_test = np.load(os.path.join(MODELS, "y_test.npy"))

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(42)
np.random.seed(42)

input_dim = X_train.shape[1]
neg = int((y_train == 0).sum())
pos = int((y_train == 1).sum())
cw = {0: len(y_train) / (2 * neg), 1: len(y_train) / (2 * pos)}
print(f"Input dim: {input_dim}, Class weights: {cw}")

# Train/val split (stratified)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# Build Keras MLP: 2 hidden layers, ReLU, dropout, sigmoid, Adam, BCE
print("Building Keras MLP...")
model = keras.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# Train
print("\nTraining (50 epochs)...")
history = model.fit(
    X_tr, y_tr, epochs=50, batch_size=32,
    validation_data=(X_val, y_val),
    class_weight=cw, verbose=1
)

# Evaluate
ypp = model.predict(X_test, verbose=0).flatten()
yp = (ypp >= 0.5).astype(int)
mlp_metrics = {
    'Model': 'MLP Neural Network',
    'Accuracy': round(accuracy_score(y_test, yp), 4),
    'Precision': round(precision_score(y_test, yp, average='macro'), 4),
    'Recall': round(recall_score(y_test, yp, average='macro'), 4),
    'F1-macro': round(f1_score(y_test, yp, average='macro'), 4),
    'AUC-ROC': round(roc_auc_score(y_test, ypp), 4),
}
print(f"\nFinal MLP metrics: {mlp_metrics}")

# Save Keras model
model.save(os.path.join(MODELS, "mlp_model.keras"))
print("Saved: mlp_model.keras")

# Wrapper for Streamlit app compatibility
class KerasMLPWrapper:
    def __init__(self, path):
        self._path = path
        self._model = None
    def _load(self):
        if self._model is None:
            self._model = keras.models.load_model(self._path)
    def predict(self, X):
        self._load()
        return (self._model.predict(X, verbose=0).flatten() >= 0.5).astype(int)
    def predict_proba(self, X):
        self._load()
        p1 = self._model.predict(X, verbose=0).flatten()
        return np.column_stack([1 - p1, p1])

joblib.dump(KerasMLPWrapper(os.path.join(MODELS, "mlp_model.keras")),
            os.path.join(MODELS, "mlp_model.joblib"))
print("Saved: mlp_model.joblib (Keras wrapper)")

# Save training history
hist = {
    'train_loss': [float(v) for v in history.history['loss']],
    'val_loss': [float(v) for v in history.history['val_loss']],
    'train_accuracy': [float(v) for v in history.history['accuracy']],
    'val_accuracy': [float(v) for v in history.history['val_accuracy']],
}
with open(os.path.join(MODELS, "mlp_history.json"), "w") as f:
    json.dump(hist, f)

# Update all_metrics.json
with open(os.path.join(MODELS, "all_metrics.json")) as f:
    all_m = json.load(f)
all_m = [m for m in all_m if m['Model'] != 'MLP Neural Network']
all_m.append(mlp_metrics)
with open(os.path.join(MODELS, "all_metrics.json"), "w") as f:
    json.dump(all_m, f, indent=2)

# Update best_params.json
with open(os.path.join(MODELS, "best_params.json")) as f:
    bp = json.load(f)
bp["MLP Neural Network"] = {
    "hidden_units": 256, "learning_rate": 0.01, "dropout_rate": 0.3,
    "epochs": 50, "batch_size": 32,
    "architecture": f"Input({input_dim}) -> Dense(256,ReLU) -> Dropout(0.3) -> Dense(256,ReLU) -> Dropout(0.3) -> Dense(1,Sigmoid)",
    "optimizer": "Adam", "loss": "binary_crossentropy", "framework": "Keras/TensorFlow"
}
with open(os.path.join(MODELS, "best_params.json"), "w") as f:
    json.dump(bp, f, indent=2)

# Update model_comparison.csv
pd.DataFrame(all_m).to_csv(os.path.join(PLOTS, "model_comparison.csv"), index=False)

print("\nAll JSON/CSV files updated.")
print("DONE")
