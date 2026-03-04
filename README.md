# Alzheimer's Disease Classification — ML Pipeline

## MSIS 522: Analytics & Machine Learning — Homework 1

A comprehensive machine learning pipeline for predicting Alzheimer's disease from clinical
patient data. This project implements the complete data science workflow: exploratory data
analysis, model training and comparison, SHAP explainability, and interactive deployment
via Streamlit.

**Live App:** [https://masudl-hub-ml-alz.streamlit.app](https://masudl-hub-ml-alz.streamlit.app)

---

## Dataset

- **Primary:** Alzheimer's Disease Dataset by Rabie El Kharoua (2024)
  - Source: [Kaggle](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset)
  - DOI: 10.34740/kaggle/dsv/8668279
  - 2,149 patients × 32 clinical features → Binary classification (Diagnosis: 0/1)
- **Secondary:** AlzheimersPrediction by ysamide
  - Source: [Hugging Face](https://huggingface.co/datasets/ysamide/AlzheimersPrediction)
  - 74,283 records × 24 features (20 categorical, 4 numerical)
  - Full pipeline run for cross-dataset comparison

## Model Performance

| Model               | Accuracy | F1-macro | AUC-ROC |
|---------------------|----------|----------|---------|
| Logistic Regression | 0.8202   | 0.8114   | 0.8961  |
| Decision Tree       | 0.9380   | 0.9322   | 0.9376  |
| Random Forest       | 0.9504   | 0.9454   | 0.9434  |
| **XGBoost (Best)**  | **0.9504** | **0.9456** | **0.9472** |
| MLP Neural Network  | 0.8202   | 0.8017   | 0.8825  |

**Best Model:** XGBoost (learning_rate=0.05, max_depth=5, n_estimators=100)

## Top SHAP Features

1. FunctionalAssessment (mean |SHAP| = 1.327)
2. ADL — Activities of Daily Living (1.103)
3. MemoryComplaints (0.830)
4. MMSE — Mini-Mental State Exam (0.819)
5. BehavioralProblems (0.671)

## Project Structure

```
ML_Alz/
├── streamlit_app.py                # Streamlit app (4 tabs via st.tabs)
├── alzheimers_data.csv             # Primary dataset (2,149 rows)
├── alzheimers_prediction_dataset.csv  # Secondary dataset (74,283 rows)
├── requirements.txt                # Pinned dependencies
├── README.md                       # This file
├── .gitignore                      # Git ignore rules
├── .streamlit/
│   └── config.toml                 # Streamlit theme configuration
├── models/
│   ├── logistic_regression.joblib  # Trained Logistic Regression
│   ├── decision_tree.joblib        # Trained Decision Tree (tuned)
│   ├── random_forest.joblib        # Trained Random Forest (tuned)
│   ├── boosted_tree.joblib         # Trained XGBoost (tuned)
│   ├── mlp_model.joblib            # Trained MLP Neural Network
│   ├── preprocessor.joblib         # Fitted StandardScaler pipeline
│   ├── all_metrics.json            # All model metrics
│   ├── best_params.json            # Best hyperparameters per model
│   ├── train_defaults.json         # Default feature values for prediction
│   ├── data_info.json              # Feature names and data splits
│   ├── shap_meta.json              # SHAP analysis metadata
│   └── mlp_history.json            # MLP training history
├── plots/
│   ├── target_distribution.png     # Target variable distribution
│   ├── d1_boxplots.png             # Boxplots by diagnosis
│   ├── d1_violin.png               # Violin plots by diagnosis
│   ├── d1_pairplot.png             # Pair plot of top features
│   ├── d1_symptoms.png             # Symptom prevalence by diagnosis
│   ├── d1_categorical_bars.png     # Demographic breakdowns
│   ├── d1_correlation.png          # Primary dataset correlation heatmap
│   ├── d2_correlation.png          # Secondary dataset correlation heatmap
│   ├── d2_country_rates.png        # Country-level diagnosis rates
│   ├── decision_tree.png           # Decision tree visualization
│   ├── rf_roc_curve.png            # Random Forest ROC curve
│   ├── all_roc_curves.png          # All models ROC curves
│   ├── model_comparison_f1.png     # F1-macro comparison bar chart
│   ├── mlp_training_history.png    # MLP loss/accuracy curves
│   ├── mlp_tuning_results.png      # MLP hyperparameter tuning grid
│   ├── shap_beeswarm.png           # SHAP beeswarm plot
│   ├── shap_bar.png                # SHAP feature importance bar
│   └── shap_waterfall.png          # SHAP waterfall (single prediction)
├── notebooks/
│   ├── analysis_part1.py           # Part 1: Descriptive analytics
│   ├── analysis_part2.py           # Part 2: Model training (LR, DT, RF, XGB)
│   ├── analysis_part2_mlp.py       # Part 2: MLP hyperparameter tuning
│   ├── analysis_part3_shap.py      # Part 3: SHAP explainability
│   ├── finalize_mlp.py             # MLP model finalization
│   ├── run_mlp_final.py            # MLP training with Keras
│   └── run_shap.py                 # SHAP analysis runner
```

## How to Run Locally

```bash
# Clone the repository
git clone https://github.com/masudl-hub/ML_Alz.git
cd ML_Alz

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app (loads pre-trained models, no retraining needed)
streamlit run streamlit_app.py
```

## Technical Details

- **Train/Test Split:** 70/30 stratified, `random_state=42`
- **Preprocessing:** StandardScaler via ColumnTransformer pipeline
- **Cross-Validation:** 5-fold CV with GridSearchCV, `scoring='f1_macro'`
- **Class Imbalance:** `class_weight='balanced'`, `scale_pos_weight`, stratified splits
- **Explainability:** SHAP TreeExplainer on best model (XGBoost)
- **App Framework:** Streamlit with `st.tabs` for navigation (4 tabs)

## Citation

Rabie El Kharoua. (2024). Alzheimer's Disease Dataset [Data set]. Kaggle.
https://doi.org/10.34740/kaggle/dsv/8668279
