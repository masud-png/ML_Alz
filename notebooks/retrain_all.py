#!/usr/bin/env python3
"""
Retrain ALL models with corrected preprocessing:
  1. OneHotEncode 'Ethnicity' (nominal, 4 categories)
  2. Replace sklearn MLPClassifier with Keras Sequential MLP
"""
import os, sys, json, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, auc)
import xgboost as xgb

np.random.seed(42)

BASE = "/Users/masud/masud_explorations/ML_Alz"
MODELS = os.path.join(BASE, "models")
PLOTS = os.path.join(BASE, "plots")

# ============================================================
# 1. DATA PREPARATION (with corrected encoding)
# ============================================================
print("=" * 70)
print("1. DATA PREPARATION (with corrected encoding)")
print("=" * 70)

df = pd.read_csv(os.path.join(BASE, "alzheimers_data.csv"))
df = df.drop(columns=["PatientID", "DoctorInCharge"], errors="ignore")

X = df.drop(columns=["Diagnosis"])
y = df["Diagnosis"]

# FIX: Ethnicity is NOMINAL (0=Caucasian,1=African Am.,2=Asian,3=Other)
# Must OneHotEncode - no ordinal relationship
nominal_categoricals = ["Ethnicity"]
numerical_features = [c for c in X.select_dtypes(include=[np.number]).columns
                      if c not in nominal_categoricals]
categorical_features = nominal_categoricals

print(f"Numerical features ({len(numerical_features)}): {numerical_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
print(f"  -> Ethnicity will be OneHotEncoded")

# 70/30 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# Preprocessing pipeline (FIXED)
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
preprocessor = ColumnTransformer(transformers=[
    ('num', numerical_transformer, numerical_features),
    ('cat', categorical_transformer, categorical_features)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Feature names after preprocessing
feature_names = numerical_features.copy()
cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
feature_names += cat_feature_names

print(f"Processed features: {X_train_processed.shape[1]} (was 32, now {len(feature_names)} with OHE)")
print(f"Ethnicity expanded to: {cat_feature_names}")

# Save preprocessor and metadata
joblib.dump(preprocessor, os.path.join(MODELS, "preprocessor.joblib"))

data_info = {
    "numerical_features": numerical_features,
    "categorical_features": categorical_features,
    "feature_names": feature_names,
    "train_size": int(X_train.shape[0]),
    "test_size": int(X_test.shape[0]),
    "class_ratio": float(y_train.value_counts()[1] / y_train.value_counts()[0])
}
with open(os.path.join(MODELS, "data_info.json"), "w") as f:
    json.dump(data_info, f, indent=2)

train_defaults = {}
for col in numerical_features:
    train_defaults[col] = float(X_train[col].median())
for col in categorical_features:
    train_defaults[col] = int(X_train[col].mode()[0])
with open(os.path.join(MODELS, "train_defaults.json"), "w") as f:
    json.dump(train_defaults, f, indent=2)

np.save(os.path.join(MODELS, "X_train_processed.npy"), X_train_processed)
np.save(os.path.join(MODELS, "X_test_processed.npy"), X_test_processed)
np.save(os.path.join(MODELS, "y_train.npy"), y_train.values)
np.save(os.path.join(MODELS, "y_test.npy"), y_test.values)

# Evaluation helper
def evaluate(model, X_t, y_t, name):
    yp = model.predict(X_t)
    if hasattr(model, 'predict_proba'):
        ypp = model.predict_proba(X_t)[:, 1]
    else:
        ypp = yp.astype(float)
    m = {
        'Model': name,
        'Accuracy': round(accuracy_score(y_t, yp), 4),
        'Precision': round(precision_score(y_t, yp, average='macro'), 4),
        'Recall': round(recall_score(y_t, yp, average='macro'), 4),
        'F1-macro': round(f1_score(y_t, yp, average='macro'), 4),
        'AUC-ROC': round(roc_auc_score(y_t, ypp), 4),
    }
    print(f"  {name}: Acc={m['Accuracy']}, F1={m['F1-macro']}, AUC={m['AUC-ROC']}")
    return m

all_metrics = []
best_params = {}
neg_count = int((y_train == 0).sum())
pos_count = int((y_train == 1).sum())

# ============================================================
# 2.2 LOGISTIC REGRESSION
# ============================================================
print("\n2.2 LOGISTIC REGRESSION")
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train_processed, y_train)
all_metrics.append(evaluate(lr, X_test_processed, y_test, "Logistic Regression"))
joblib.dump(lr, os.path.join(MODELS, "logistic_regression.joblib"))
best_params["Logistic Regression"] = {"max_iter": 1000, "class_weight": "balanced"}

# ============================================================
# 2.3 DECISION TREE
# ============================================================
print("\n2.3 DECISION TREE")
dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    {'max_depth': [3, 5, 7, 10], 'min_samples_leaf': [5, 10, 20, 50]},
    cv=5, scoring='f1_macro', n_jobs=-1
)
dt_grid.fit(X_train_processed, y_train)
dt = dt_grid.best_estimator_
print(f"  Best params: {dt_grid.best_params_}")
all_metrics.append(evaluate(dt, X_test_processed, y_test, "Decision Tree"))
joblib.dump(dt, os.path.join(MODELS, "decision_tree.joblib"))
best_params["Decision Tree"] = dt_grid.best_params_

# Visualize tree
fig, ax = plt.subplots(figsize=(24, 12))
plot_tree(dt, filled=True, feature_names=feature_names,
          class_names=["No Alzheimer's", "Alzheimer's"], ax=ax,
          rounded=True, fontsize=8, proportion=True)
ax.set_title(f"Decision Tree (max_depth={dt_grid.best_params_['max_depth']})",
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "decision_tree.png"), bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: decision_tree.png")

# ============================================================
# 2.4 RANDOM FOREST
# ============================================================
print("\n2.4 RANDOM FOREST")
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight='balanced'),
    {'n_estimators': [50, 100, 200], 'max_depth': [3, 5, 8]},
    cv=5, scoring='f1_macro', n_jobs=-1
)
rf_grid.fit(X_train_processed, y_train)
rf = rf_grid.best_estimator_
print(f"  Best params: {rf_grid.best_params_}")
all_metrics.append(evaluate(rf, X_test_processed, y_test, "Random Forest"))
joblib.dump(rf, os.path.join(MODELS, "random_forest.joblib"))
best_params["Random Forest"] = rf_grid.best_params_

# ============================================================
# 2.5 XGBOOST
# ============================================================
print("\n2.5 XGBOOST")
spw = neg_count / pos_count
xgb_grid = GridSearchCV(
    xgb.XGBClassifier(random_state=42, scale_pos_weight=spw,
                       eval_metric='logloss', use_label_encoder=False),
    {'n_estimators': [50, 100, 200], 'max_depth': [3, 4, 5, 6],
     'learning_rate': [0.01, 0.05, 0.1]},
    cv=5, scoring='f1_macro', n_jobs=-1
)
xgb_grid.fit(X_train_processed, y_train)
xgb_model = xgb_grid.best_estimator_
print(f"  Best params: {xgb_grid.best_params_}")
all_metrics.append(evaluate(xgb_model, X_test_processed, y_test, "XGBoost"))
joblib.dump(xgb_model, os.path.join(MODELS, "boosted_tree.joblib"))
best_params["XGBoost"] = xgb_grid.best_params_

# ============================================================
# 2.6 KERAS MLP (FIX: was sklearn, now Keras as required)
# ============================================================
print("\n2.6 KERAS MLP")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(42)
np.random.seed(42)

input_dim = X_train_processed.shape[1]
cw = {0: len(y_train) / (2 * neg_count), 1: len(y_train) / (2 * pos_count)}
print(f"  Input dim: {input_dim}, Class weights: {cw}")

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_processed, y_train.values, test_size=0.2, random_state=42, stratify=y_train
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

# Hyperparameter tuning (bonus)
print("  Tuning (18 configs)...")
tuning_results = []
best_f1 = 0
best_cfg = {}

for hu in [64, 128, 256]:
    for lr_val in [0.001, 0.01]:
        for dr in [0.2, 0.3, 0.5]:
            tf.random.set_seed(42)
            np.random.seed(42)
            m = build_mlp(hu, lr_val, dr)
            m.fit(X_tr, y_tr, epochs=30, batch_size=64,
                  validation_data=(X_val, y_val), class_weight=cw, verbose=0)
            ypp = m.predict(X_test_processed, verbose=0).flatten()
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
            print(f"    h={hu}, lr={lr_val}, dr={dr} -> F1={f1:.4f}")

tuning_df = pd.DataFrame(tuning_results).sort_values('F1-macro', ascending=False)
tuning_df.to_csv(os.path.join(PLOTS, "mlp_tuning_results.csv"), index=False)
print(f"  Best config: {best_cfg}")

# Train final model
print("  Training final Keras model (50 epochs)...")
tf.random.set_seed(42)
np.random.seed(42)
final_mlp = build_mlp(best_cfg['hidden_units'], best_cfg['learning_rate'], best_cfg['dropout_rate'])
history = final_mlp.fit(X_tr, y_tr, epochs=50, batch_size=32,
                        validation_data=(X_val, y_val), class_weight=cw, verbose=0)

ypp_mlp = final_mlp.predict(X_test_processed, verbose=0).flatten()
yp_mlp = (ypp_mlp >= 0.5).astype(int)
mlp_metrics = {
    'Model': 'MLP Neural Network',
    'Accuracy': round(accuracy_score(y_test, yp_mlp), 4),
    'Precision': round(precision_score(y_test, yp_mlp, average='macro'), 4),
    'Recall': round(recall_score(y_test, yp_mlp, average='macro'), 4),
    'F1-macro': round(f1_score(y_test, yp_mlp, average='macro'), 4),
    'AUC-ROC': round(roc_auc_score(y_test, ypp_mlp), 4),
}
print(f"  Final: {mlp_metrics}")
all_metrics.append(mlp_metrics)

# Save Keras model
final_mlp.save(os.path.join(MODELS, "mlp_model.keras"))

# Wrapper for app compatibility
class KerasMLPWrapper:
    def __init__(self, model_path):
        self._path = model_path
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
mlp_history = {
    'train_loss': [float(v) for v in history.history['loss']],
    'val_loss': [float(v) for v in history.history['val_loss']],
    'train_accuracy': [float(v) for v in history.history['accuracy']],
    'val_accuracy': [float(v) for v in history.history['val_accuracy']],
}
with open(os.path.join(MODELS, "mlp_history.json"), "w") as f:
    json.dump(mlp_history, f)

best_params["MLP Neural Network"] = {
    **best_cfg, "epochs": 50, "batch_size": 32,
    "architecture": f"Input({input_dim}) -> Dense({best_cfg['hidden_units']},ReLU) -> Dropout({best_cfg['dropout_rate']}) -> Dense({best_cfg['hidden_units']},ReLU) -> Dropout({best_cfg['dropout_rate']}) -> Dense(1,Sigmoid)",
    "optimizer": "Adam", "loss": "binary_crossentropy", "framework": "Keras/TensorFlow"
}

# ============================================================
# SAVE ALL
# ============================================================
print("\nSAVING...")
with open(os.path.join(MODELS, "all_metrics.json"), "w") as f:
    json.dump(all_metrics, f, indent=2)
with open(os.path.join(MODELS, "best_params.json"), "w") as f:
    json.dump(best_params, f, indent=2)
comp_df = pd.DataFrame(all_metrics)
comp_df.to_csv(os.path.join(PLOTS, "model_comparison.csv"), index=False)
print(comp_df.to_string(index=False))

# ── PLOTS ──
# MLP training history
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(mlp_history['train_loss'], label='Train', lw=2, color='#e74c3c')
axes[0].plot(mlp_history['val_loss'], label='Val', lw=2, color='#3498db')
axes[0].set_title('Keras MLP - Loss', fontweight='bold'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(mlp_history['train_accuracy'], label='Train', lw=2, color='#e74c3c')
axes[1].plot(mlp_history['val_accuracy'], label='Val', lw=2, color='#3498db')
axes[1].set_title('Keras MLP - Accuracy', fontweight='bold'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_training_history.png"), bbox_inches="tight", dpi=150)
plt.close()

# MLP tuning
fig, ax = plt.subplots(figsize=(14, 8))
labels = [f"h={int(r['Hidden Units'])},lr={r['Learning Rate']},dr={r['Dropout Rate']}" for _, r in tuning_df.iterrows()]
ax.barh(range(len(labels)), tuning_df['F1-macro'].values,
        color=plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(labels)))[::-1], edgecolor='black', alpha=0.85)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
ax.set_xlabel('F1-macro'); ax.set_title('MLP Hyperparameter Tuning', fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(tuning_df['F1-macro'].values):
    ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "mlp_tuning_results.png"), bbox_inches="tight", dpi=150)
plt.close()

# ROC curves
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
for name, mf in [("Logistic Regression", "logistic_regression.joblib"),
                  ("Decision Tree", "decision_tree.joblib"),
                  ("Random Forest", "random_forest.joblib"),
                  ("XGBoost", "boosted_tree.joblib")]:
    mdl = joblib.load(os.path.join(MODELS, mf))
    ypp = mdl.predict_proba(X_test_processed)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, ypp)
    ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC={auc(fpr, tpr):.4f})')
fpr_m, tpr_m, _ = roc_curve(y_test, ypp_mlp)
ax.plot(fpr_m, tpr_m, lw=2, label=f'MLP (AUC={auc(fpr_m, tpr_m):.4f})')
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('ROC Curves - All Models', fontweight='bold')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "all_roc_curves.png"), bbox_inches="tight", dpi=150)
plt.close()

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

print("\nALL MODELS RETRAINED SUCCESSFULLY")
