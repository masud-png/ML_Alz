#!/usr/bin/env python3
"""Deep analysis of Dataset 2 for pipeline planning."""
import pandas as pd, numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

BASE = "/Users/masud/masud_explorations/ML_Alz"
df = pd.read_csv(f"{BASE}/alzheimers_prediction_dataset.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# Find the actual target column dynamically
target_col = [c for c in df.columns if "Diagnosis" in c][0]
print(f"Target column found: '{target_col}'")
df["_target"] = (df[target_col] == "Yes").astype(int)

# Encode everything for analysis
df_enc = df.drop(columns=[target_col]).copy()
cat_cols_original = df_enc.select_dtypes(include="object").columns.tolist()
for col in cat_cols_original:
    df_enc[col] = LabelEncoder().fit_transform(df_enc[col])

X = df_enc.drop(columns=["_target"])
y = df_enc["_target"]

# 1. Mutual Information
print("Computing mutual information (this may take a moment on 74K rows)...")
mi = mutual_info_classif(X, y, random_state=42, n_neighbors=5)
mi_df = pd.DataFrame({"Feature": X.columns, "MI": mi}).sort_values("MI", ascending=False)
print("\n=== MUTUAL INFORMATION (non-linear relevance) ===")
print(mi_df.to_string(index=False))

# 2. Train/test split
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(f"\nTrain: {len(X_tr)}, Test: {len(X_te)}")

# 3. Quick RF on 10K subsample
idx = np.random.RandomState(42).choice(len(X_tr), size=10000, replace=False)
rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
rf.fit(X_tr.iloc[idx], y_tr.iloc[idx])
y_pred = rf.predict(X_te)
y_prob = rf.predict_proba(X_te)[:,1]
print(f"\n=== QUICK RF (10K train subset) ===")
print(f"Accuracy: {accuracy_score(y_te, y_pred):.4f}")
print(f"F1-macro: {f1_score(y_te, y_pred, average='macro'):.4f}")
print(f"AUC-ROC:  {roc_auc_score(y_te, y_prob):.4f}")

# 4. Full RF
rf2 = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
rf2.fit(X_tr, y_tr)
y_pred2 = rf2.predict(X_te)
y_prob2 = rf2.predict_proba(X_te)[:,1]
print(f"\n=== FULL RF (52K train) ===")
print(f"Accuracy: {accuracy_score(y_te, y_pred2):.4f}")
print(f"F1-macro: {f1_score(y_te, y_pred2, average='macro'):.4f}")
print(f"AUC-ROC:  {roc_auc_score(y_te, y_prob2):.4f}")

# 5. Feature importances
fi = pd.DataFrame({"Feature": X.columns, "Importance": rf2.feature_importances_}).sort_values("Importance", ascending=False)
print(f"\n=== RF FEATURE IMPORTANCES ===")
print(fi.to_string(index=False))

# 6. Age-only LR baseline
lr_age = LogisticRegression(random_state=42, max_iter=1000)
lr_age.fit(X_tr[["Age"]], y_tr)
y_pred_age = lr_age.predict(X_te[["Age"]])
y_prob_age = lr_age.predict_proba(X_te[["Age"]])[:,1]
print(f"\n=== LR WITH AGE ONLY ===")
print(f"Accuracy: {accuracy_score(y_te, y_pred_age):.4f}")
print(f"F1-macro: {f1_score(y_te, y_pred_age, average='macro'):.4f}")
print(f"AUC-ROC:  {roc_auc_score(y_te, y_prob_age):.4f}")

# 7. Age + top MI features
actual_cols = []
for c in X.columns:
    if "Age" == c or "Family" in c or "Genetic" in c:
        actual_cols.append(c)
print(f"\n=== KEY COLUMNS: {actual_cols} ===")
if len(actual_cols) >= 2:
    lr3 = LogisticRegression(random_state=42, max_iter=1000)
    lr3.fit(X_tr[actual_cols], y_tr)
    y_pred3 = lr3.predict(X_te[actual_cols])
    y_prob3 = lr3.predict_proba(X_te[actual_cols])[:,1]
    print(f"Accuracy: {accuracy_score(y_te, y_pred3):.4f}")
    print(f"F1-macro: {f1_score(y_te, y_pred3, average='macro'):.4f}")
    print(f"AUC-ROC:  {roc_auc_score(y_te, y_prob3):.4f}")

# 8. Synthetic data checks
print(f"\n=== SYNTHETIC DATA CHECKS ===")
for col in ["Age", "BMI", "Cognitive Test Score", "Education Level"]:
    print(f"{col}: min={df[col].min()}, max={df[col].max()}, unique={df[col].nunique()}, skew={df[col].skew():.3f}")

for col in ["Country", "Gender", "Smoking Status", "Physical Activity Level"]:
    vc = df[col].value_counts()
    ratio = vc.max() / vc.min()
    print(f"{col}: max/min ratio = {ratio:.3f}")

# 9. Age bins x Diagnosis rate
df["AgeBin"] = pd.cut(df["Age"], bins=[49,60,70,80,95], labels=["50-60","61-70","71-80","81-95"])
ct = pd.crosstab(df["AgeBin"], df["_target"], normalize="index")
ct.columns = ["No_Alz", "Yes_Alz"]
print(f"\n=== AGE BIN x DIAGNOSIS RATE ===")
print(ct.round(4).to_string())

# 10. XGBoost quick test
try:
    import xgboost as xgb
    xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="logloss")
    xgb_model.fit(X_tr, y_tr)
    y_pred_xgb = xgb_model.predict(X_te)
    y_prob_xgb = xgb_model.predict_proba(X_te)[:,1]
    print(f"\n=== FULL XGBoost ===")
    print(f"Accuracy: {accuracy_score(y_te, y_pred_xgb):.4f}")
    print(f"F1-macro: {f1_score(y_te, y_pred_xgb, average='macro'):.4f}")
    print(f"AUC-ROC:  {roc_auc_score(y_te, y_prob_xgb):.4f}")
except Exception as e:
    print(f"XGBoost error: {e}")
