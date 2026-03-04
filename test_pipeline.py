import pandas as pd
import numpy as np
import joblib
import json
import shap

# Load everything
preprocessor = joblib.load('models/preprocessor.joblib')
defaults = json.load(open('models/train_defaults.json'))
metrics = json.load(open('models/all_metrics.json'))
params = json.load(open('models/best_params.json'))

FEATURE_NAMES = [
    'Age', 'Gender', 'Ethnicity', 'EducationLevel', 'BMI', 'Smoking',
    'AlcoholConsumption', 'PhysicalActivity', 'DietQuality', 'SleepQuality',
    'FamilyHistoryAlzheimers', 'CardiovascularDisease', 'Diabetes',
    'Depression', 'HeadInjury', 'Hypertension', 'SystolicBP', 'DiastolicBP',
    'CholesterolTotal', 'CholesterolLDL', 'CholesterolHDL',
    'CholesterolTriglycerides', 'MMSE', 'FunctionalAssessment',
    'MemoryComplaints', 'BehavioralProblems', 'ADL', 'Confusion',
    'Disorientation', 'PersonalityChanges', 'DifficultyCompletingTasks',
    'Forgetfulness',
]

# Build test input
input_df = pd.DataFrame([defaults], columns=FEATURE_NAMES)
X_proc = preprocessor.transform(input_df)
print(f'Processed shape: {X_proc.shape}')

# Test all 5 models
models_to_test = [
    ('Logistic Regression', 'logistic_regression.joblib'),
    ('Decision Tree', 'decision_tree.joblib'),
    ('Random Forest', 'random_forest.joblib'),
    ('XGBoost', 'boosted_tree.joblib'),
    ('MLP', 'mlp_model.joblib'),
]

for name, fname in models_to_test:
    model = joblib.load(f'models/{fname}')
    pred = model.predict(X_proc)[0]
    prob = model.predict_proba(X_proc)[0]
    print(f'{name}: pred={pred}, probs=[{prob[0]:.4f}, {prob[1]:.4f}]')

# Test SHAP
xgb = joblib.load('models/boosted_tree.joblib')
explainer = shap.TreeExplainer(xgb)
sv = explainer(X_proc)
sv.feature_names = FEATURE_NAMES
print(f'SHAP values shape: {sv.values.shape}')
print(f'SHAP base value: {sv.base_values[0]:.4f}')

# Print metrics summary
print()
print('=== MODEL METRICS ===')
for model_name, m in metrics.items():
    f1 = m.get('F1-macro', 'N/A')
    auc = m.get('AUC-ROC', 'N/A')
    acc = m.get('Accuracy', 'N/A')
    if isinstance(f1, float):
        print(f'{model_name}: Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}')
    else:
        print(f'{model_name}: {m}')

# Print best params
print()
print('=== BEST PARAMS ===')
for model_name, p in params.items():
    print(f'{model_name}: {p}')

print()
print('ALL TESTS PASSED')
