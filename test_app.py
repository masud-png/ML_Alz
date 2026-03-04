import json, os, numpy as np, pandas as pd, joblib
from sklearn.metrics import accuracy_score

BASE = '/Users/masud/masud_explorations/ML_Alz'
MODELS = os.path.join(BASE, 'models')
PLOTS = os.path.join(BASE, 'plots')

print('=== TAB 1: EXECUTIVE SUMMARY ===')
metrics = json.load(open(os.path.join(MODELS, 'all_metrics.json')))
df = pd.DataFrame(metrics)
print(df.to_string(index=False))
best = df.loc[df['F1-macro'].idxmax()]
print(f'Best model: {best["Model"]} (F1={best["F1-macro"]:.4f})')

print()
print('=== TAB 2: EDA ===')
ds_info = json.load(open(os.path.join(PLOTS, 'dataset_info.json')))
print(f'Dataset 1: {ds_info.get("d1_shape", "?")}')
print(f'Dataset 2: {ds_info.get("d2_shape", "?")}')
eda_plots = [f for f in os.listdir(PLOTS) if f.startswith('d1_') or f.startswith('d2_')]
print(f'EDA plots: {len(eda_plots)}')

print()
print('=== TAB 3: MODEL COMPARISON ===')
X_test = np.load(os.path.join(MODELS, 'X_test_processed.npy'))
y_test = np.load(os.path.join(MODELS, 'y_test.npy'))
for name, fname in [('LR','logistic_regression.joblib'),('DT','decision_tree.joblib'),('RF','random_forest.joblib'),('XGB','boosted_tree.joblib'),('MLP','mlp_model.joblib')]:
    model = joblib.load(os.path.join(MODELS, fname))
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f'  {name}: accuracy={acc:.4f} (live prediction on test set)')
comparison_plots = [f for f in os.listdir(PLOTS) if 'comparison' in f or 'roc' in f]
print(f'Comparison plots: {len(comparison_plots)}')

print()
print('=== TAB 4: SHAP / EXPLAINABILITY ===')
shap_meta = json.load(open(os.path.join(MODELS, 'shap_meta.json')))
print(f'Best model for SHAP: {shap_meta["best_model"]}')
print(f'Top features: {shap_meta["top_features"][:5]}')
shap_plots = [f for f in os.listdir(PLOTS) if f.startswith('shap_')]
print(f'SHAP plots: {len(shap_plots)}')

print()
print('ALL 4 TABS VALIDATED OK')
