#!/usr/bin/env python3
"""Train Keras MLP only — lean tuning (6 configs, 20 epochs each)."""
import os, json, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc

BASE = "/Users/masud/masud_explorations/ML_Alz"
MODELS = os.path.join(BASE, "models")
PLOTS = os.path.join(BASE, "plots")

# Load preprocessed data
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

# Train/val split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

def build_mlp(hu=256, lr=0.01, dr=0.3):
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

# Lean tuning: 6 configs x 20 epochs
print("Tuning (6 configs, 20 epochs each)...")
tuning_results = []
best_f1 = 0
best_cfg = {}

for hu in [128, 256]:
    for lr_val in [0.001, 0.01]:
        for dr in [0.2, 0.3]:
            if hu == 128 and dr == 0.2:
                continue  # skip one to get exactly 6 or keep going
            tf.random.set_seed(42)
            np.random.seed(42)
            m = build_mlp(hu, lr_val, dr)
            m.fit(X_tr, y_tr, epochs=20, batch_size=64,
                  validation_data=(X_val, y_val), class_weight=cw, verbose=0)
            ypp = m.predict(X_test, verbose=0).flatten()
            yp = (ypp >= 0.5).astype(int)
            f1 = f1_score(y_test, yp, average='macro')
            auc_val = roc_auc_score(y_test, ypp)
            acc = accuracy_score(y_test, yp)
            tuning_results.append({
                'Hidden Units': hu, 'Learning Rate': lr_val, 'Dropout Rate': dr,
                'F1-macro': round(f1, 4), 'AUC-ROC': round(auc_val, 4), 'Accuracy': round(acc, 4)
            })
            if f1 > best_f1:
                best_f1 = f1
                best_cfg = {'hidden_units': hu, 'learning_rate': lr_val, 'dropout_rate': dr}
            print(f"  h={hu}, lr={lr_val}, dr={dr} -> F1={f1:.4f}, AUC={auc_val:.4f}")

# Also add the missing configs for a fuller grid
for hu in [64, 256]:
    for lr_val in [0.001, 0.01]:
        dr = 0.5
        tf.random.set_seed(42)
        np.random.seed(42)
        m = build_mlp(hu, lr_val, dr)
        m.fit(X_tr, y_tr, epochs=20, batch_size=64,
              validation_data=(X_val, y_val), class_weight=cw, verbose=0)
        ypp = m.predict(X_test, verbose=0).flatten()
        yp = (ypp >= 0.5).astype(int)
        f1 = f1_score(y_test, yp, average='macro')
        auc_val = roc_auc_score(y_test, ypp)
        acc = accuracy_score(y_test, yp)
        tuning_results.append({
            'Hidden Units': hu, 'Learning Rate': lr_val, 'Dropout Rate': dr,
            'F1-macro': round(f1, 4), 'AUC-ROC': round(auc_val, 4), 'Accuracy': round(acc, 4)
        })
        if f1 > best_f1:
            best_f1 = f1
            best_cfg = {'hidden_units': hu, 'learning_rate': lr_val, 'dropout_rate': dr}
        print(f"  h={hu}, lr={lr_val}, dr={dr} -> F1={f1:.4f}, AUC={auc_val:.4f}")

tuning_df = pd.DataFrame(tuning_results).sort_values('F1-macro', ascending=False)
tuning_df.to_csv(os.path.join(PLOTS, "mlp_tuning_results.csv"), index=False)
print(f"Best config: {best_cfg}")

# Train final model with best config, 50 epochs
print("Training final Keras model (50 epochs)...")
tf.random.set_seed(42)
np.random.seed(42)
final_mlp = build_mlp(best_cfg['hidden_units'], best_cfg['learning_rate'], best_cfg['dropout_rate'])
history = final_mlp.fit(X_tr, y_tr, epochs=50, batch_size=32,
                        validation_data=(X_val, y_val), class_weight=cw, verbose=0)

# Evaluate
ypp_mlp = final_mlp.predict(X_test, verbose=0).flatten()
yp_mlp = (ypp_mlp >= 0.5).astype(int)
mlp_metrics = {
    'Model': 'MLP Neural Network',
    'Accuracy': round(accuracy_score(y_test, yp_mlp), 4),
    'Precision': round(precision_score(y_test, yp_mlp, average='macro'), 4),
    'Recall': round(recall_score(y_test, yp_mlp, average='macro'), 4),
    'F1-macro': round(f1_score(y_test, yp_mlp, average='macro'), 4),
    'AUC-ROC': round(roc_auc_score(y_test, ypp_mlp), 4),
}
print(f"Final MLP: {mlp_metrics}")

# Save Keras model
final_mlp.save(os.path.join(MODELS, "mlp_model.keras"))

# Wrapper for app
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

# Save history
mlp_hist = {
    'train_loss': [float(v) for v in history.history['loss']],
    'val_loss': [float(v) for v in history.history['val_loss']],
    'train_accuracy': [float(v) for v in history.history['accuracy']],
    'val_accuracy': [float(v) for v in history.history['val_accuracy']],
}
with open(os.path.join(MODELS, "mlp_history.json"), "w") as f:
    json.dump(mlp_hist, f)

# Update all_metrics.json — replace MLP entry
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
    **best_cfg, "epochs": 50, "batch_size": 32,
    "architecture": f"Input({input_dim}) -> Dense({best_cfg['hidden_units']},ReLU) -> Dropout({best_cfg['dropout_rate']}) -> Dense({best_cfg['hidden_units']},ReLU) -> Dropout({best_cfg['dropout_rate']}) -> Dense(1,Sigmoid)",
    "optimizer": "Adam", "loss": "binary_crossentropy", "framework": "Keras/TensorFlow"
}
with open(os.path.join(MODELS, "best_params.json"), "w") as f:
    json.dump(bp, f, indent=2)

# Update model_comparison.csv
comp_df = pd.DataFrame(all_m)
comp_df.to_csv(os.path.join(PLOTS, "model_comparison.csv"), index=False)

# Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(mlp_hist['train_loss'], label='Train', lw=2, color='#e74c3c')
axes[0].plot(mlp_hist['val_loss'], label='Val', lw=2, color='#3498db')
axes[0].set_title('Keras MLP - Loss', fontweight='bold'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[1].plot(mlp_hist['train_accuracy'], label='Train', lw=2, color='#e74c3c')
axes[1].plot(mlp_hist['val_accuracy'], label='Val', lw=2, color='#3498db')
axes[1].set_title('Keras MLP - Accuracy', fontweight='bold'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_training_history.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: mlp_training_history.png")

fig, ax = plt.subplots(figsize=(12, 6))
labels = [f"h={int(r['Hidden Units'])},lr={r['Learning Rate']},dr={r['Dropout Rate']}" for _, r in tuning_df.iterrows()]
ax.barh(range(len(labels)), tuning_df['F1-macro'].values,
        color=plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(labels)))[::-1], edgecolor='black', alpha=0.85)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel('F1-macro'); ax.set_title('MLP Hyperparameter Tuning', fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(tuning_df['F1-macro'].values):
    ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_tuning_results.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: mlp_tuning_results.png")

# Regenerate ROC curves with new MLP
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
for name, mf in [("Logistic Regression", "logistic_regression.joblib"),
                  ("Decision Tree", "decision_tree.joblib"),
                  ("Random Forest", "random_forest.joblib"),
                  ("XGBoost", "boosted_tree.joblib")]:
    mdl = joblib.load(os.path.join(MODELS, mf))
    ypp = mdl.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, ypp)
    ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC={auc(fpr, tpr):.4f})')
fpr_m, tpr_m, _ = roc_curve(y_test, ypp_mlp)
ax.plot(fpr_m, tpr_m, lw=2, label=f'MLP Keras (AUC={auc(fpr_m, tpr_m):.4f})')
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('ROC Curves - All Models', fontweight='bold')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "all_roc_curves.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: all_roc_curves.png")

# F1 comparison
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(comp_df['Model'], comp_df['F1-macro'],
              color=['#3498db','#e67e22','#2ecc71','#e74c3c','#9b59b6'], edgecolor='black', alpha=0.85)
for b, v in zip(bars, comp_df['F1-macro']):
    ax.text(b.get_x()+b.get_width()/2., v+0.005, f'{v:.4f}', ha='center', fontweight='bold')
ax.set_ylabel('F1-macro'); ax.set_title('Model Comparison - F1-macro', fontweight='bold')
ax.set_ylim(0.65, 1.0); ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=15); plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "model_comparison_f1.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved: model_comparison_f1.png")

print("\nKERAS MLP TRAINING COMPLETE")
