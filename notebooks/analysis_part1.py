#!/usr/bin/env python3
"""Part 1: Descriptive Analytics - EDA and Visualizations"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import json, os

np.random.seed(42)
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 150

BASE_DIR = "/Users/masud/masud_explorations/ML_Alz"
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

print("Loading datasets...")
df1 = pd.read_csv(os.path.join(BASE_DIR, "alzheimers_data.csv"))
df2 = pd.read_csv(os.path.join(BASE_DIR, "alzheimers_prediction_dataset.csv"))

# Clean columns
df1 = df1.drop(columns=["PatientID", "DoctorInCharge"], errors="ignore")
df2 = df2.drop(columns=["Unnamed: 0"], errors="ignore")

# Find and encode target for dataset 2
target2_col = [c for c in df2.columns if "Diagnosis" in c][-1]
df2["Diagnosis"] = (df2[target2_col] == "Yes").astype(int)
df2 = df2.drop(columns=[target2_col], errors="ignore")

print(f"Dataset 1: {df1.shape}, Target: {df1['Diagnosis'].value_counts().to_dict()}")
print(f"Dataset 2: {df2.shape}, Target: {df2['Diagnosis'].value_counts().to_dict()}")

# ============ 1.1 Dataset Info ============
dataset_info = {
    "dataset1": {
        "name": "Alzheimer's Disease Dataset (Rabie El Kharoua, 2024)",
        "rows": int(df1.shape[0]),
        "features": int(df1.shape[1] - 1),
        "numerical_features": int(len(df1.select_dtypes(include=[np.number]).columns) - 1),
        "categorical_features": int(len(df1.select_dtypes(include=["object"]).columns)),
        "target": "Diagnosis (0=No, 1=Yes)",
        "class_0": int(df1["Diagnosis"].value_counts().get(0, 0)),
        "class_1": int(df1["Diagnosis"].value_counts().get(1, 0)),
    },
    "dataset2": {
        "name": "Alzheimer's Prediction Dataset",
        "rows": int(df2.shape[0]),
        "features": int(df2.shape[1] - 1),
        "numerical_features": int(len(df2.select_dtypes(include=[np.number]).columns) - 1),
        "categorical_features": int(len(df2.select_dtypes(include=["object"]).columns)),
        "target": "Diagnosis (0=No, 1=Yes)",
        "class_0": int(df2["Diagnosis"].value_counts().get(0, 0)),
        "class_1": int(df2["Diagnosis"].value_counts().get(1, 0)),
    }
}
with open(os.path.join(PLOTS_DIR, "dataset_info.json"), "w") as f:
    json.dump(dataset_info, f, indent=2)
print("Saved dataset_info.json")

# ============ 1.2 Target Distribution ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (df, name) in zip(axes, [(df1, "Dataset 1: Clinical (2,149 rows)"), (df2, "Dataset 2: Prediction (74,283 rows)")]):
    counts = df["Diagnosis"].value_counts().sort_index()
    bars = ax.bar(["No Alzheimer's (0)", "Alzheimer's (1)"], counts.values,
                  color=["#2ecc71", "#e74c3c"], edgecolor="black", alpha=0.85)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(counts)*0.02,
                f'{val}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom', fontweight='bold', fontsize=10)
    ax.set_title(f"Target Distribution - {name}", fontsize=12, fontweight='bold')
    ax.set_ylabel("Count")
    ax.set_xlabel("Diagnosis")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "target_distribution.png"), bbox_inches="tight")
plt.close()
print("Saved: target_distribution.png")

# ============ 1.3 Feature Distributions ============

# --- DATASET 1 ---

# Plot 1: Boxplots of key numerical features
key_num_d1 = ["Age", "MMSE", "FunctionalAssessment", "ADL", "BMI", "SleepQuality"]
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for ax, feat in zip(axes.flatten(), key_num_d1):
    sns.boxplot(data=df1, x="Diagnosis", y=feat, ax=ax, palette=["#2ecc71", "#e74c3c"],
                hue="Diagnosis", legend=False)
    ax.set_xticklabels(["No Alzheimer's", "Alzheimer's"])
    ax.set_title(f"{feat} by Diagnosis", fontweight='bold')
plt.suptitle("Dataset 1: Key Feature Distributions by Diagnosis", fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d1_boxplots.png"), bbox_inches="tight")
plt.close()
print("Saved: d1_boxplots.png")

# Plot 2: Violin plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, feat in zip(axes, ["MMSE", "FunctionalAssessment", "ADL"]):
    sns.violinplot(data=df1, x="Diagnosis", y=feat, ax=ax, palette=["#2ecc71", "#e74c3c"],
                   hue="Diagnosis", legend=False, inner="box", cut=0)
    ax.set_xticklabels(["No Alzheimer's", "Alzheimer's"])
    ax.set_title(f"{feat} - Violin Plot", fontweight='bold')
plt.suptitle("Dataset 1: Violin Plots of Cognitive/Functional Scores", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d1_violin.png"), bbox_inches="tight")
plt.close()
print("Saved: d1_violin.png")

# Plot 3: Pair plot
pairplot_feats = ["MMSE", "FunctionalAssessment", "ADL", "Age", "BMI", "Diagnosis"]
g = sns.pairplot(df1[pairplot_feats], hue="Diagnosis", palette=["#2ecc71", "#e74c3c"],
                 diag_kind="kde", plot_kws={"alpha": 0.4, "s": 15})
g.figure.suptitle("Dataset 1: Pair Plot of Key Features", y=1.02, fontweight='bold')
g.savefig(os.path.join(PLOTS_DIR, "d1_pairplot.png"), bbox_inches="tight")
plt.close()
print("Saved: d1_pairplot.png")

# Plot 4: Categorical features vs target
cat_feats_d1 = ["Gender", "Ethnicity", "EducationLevel", "Smoking",
                "FamilyHistoryAlzheimers", "Depression"]
cat_labels_d1 = {
    "Gender": {0: "Male", 1: "Female"},
    "Ethnicity": {0: "Caucasian", 1: "African Am.", 2: "Asian", 3: "Other"},
    "EducationLevel": {0: "None", 1: "High School", 2: "Bachelor's", 3: "Higher"},
    "Smoking": {0: "No", 1: "Yes"},
    "FamilyHistoryAlzheimers": {0: "No", 1: "Yes"},
    "Depression": {0: "No", 1: "Yes"}
}
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for ax, feat in zip(axes.flatten(), cat_feats_d1):
    ct = pd.crosstab(df1[feat], df1["Diagnosis"], normalize="index") * 100
    ct.columns = ["No Alzheimer's", "Alzheimer's"]
    if feat in cat_labels_d1:
        ct.index = [cat_labels_d1[feat].get(i, i) for i in ct.index]
    ct.plot(kind="bar", stacked=True, ax=ax, color=["#2ecc71", "#e74c3c"], edgecolor="black", alpha=0.85)
    ax.set_title(f"{feat} vs Diagnosis", fontweight='bold')
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("")
    ax.legend(loc="upper right", fontsize=8)
    ax.tick_params(axis='x', rotation=0)
plt.suptitle("Dataset 1: Categorical Features vs Diagnosis", fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d1_categorical_bars.png"), bbox_inches="tight")
plt.close()
print("Saved: d1_categorical_bars.png")

# Plot 5: Symptoms comparison
symptom_feats = ["MemoryComplaints", "BehavioralProblems", "Confusion",
                 "Disorientation", "PersonalityChanges", "DifficultyCompletingTasks", "Forgetfulness"]
symptom_rates = pd.DataFrame({
    "No Alzheimer's": df1[df1["Diagnosis"]==0][symptom_feats].mean() * 100,
    "Alzheimer's": df1[df1["Diagnosis"]==1][symptom_feats].mean() * 100
})
fig, ax = plt.subplots(figsize=(12, 6))
symptom_rates.plot(kind="barh", ax=ax, color=["#2ecc71", "#e74c3c"], edgecolor="black", alpha=0.85)
ax.set_title("Dataset 1: Symptom Prevalence by Diagnosis", fontsize=14, fontweight='bold')
ax.set_xlabel("Prevalence (%)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d1_symptoms.png"), bbox_inches="tight")
plt.close()
print("Saved: d1_symptoms.png")

# --- DATASET 2 ---

# Plot 6: Boxplots
key_num_d2 = ["Age", "Cognitive Test Score", "BMI", "Education Level"]
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, feat in zip(axes, key_num_d2):
    sns.boxplot(data=df2, x="Diagnosis", y=feat, ax=ax, palette=["#2ecc71", "#e74c3c"],
                hue="Diagnosis", legend=False)
    ax.set_xticklabels(["No Alzheimer's", "Alzheimer's"])
    ax.set_title(f"{feat} by Diagnosis", fontweight='bold')
plt.suptitle("Dataset 2: Key Feature Distributions by Diagnosis", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d2_boxplots.png"), bbox_inches="tight")
plt.close()
print("Saved: d2_boxplots.png")

# Plot 7: Violin
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, feat in zip(axes, ["Cognitive Test Score", "BMI"]):
    sns.violinplot(data=df2, x="Diagnosis", y=feat, ax=ax, palette=["#2ecc71", "#e74c3c"],
                   hue="Diagnosis", legend=False, inner="box", cut=0)
    ax.set_xticklabels(["No Alzheimer's", "Alzheimer's"])
    ax.set_title(f"{feat} - Violin Plot", fontweight='bold')
plt.suptitle("Dataset 2: Violin Plots", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d2_violin.png"), bbox_inches="tight")
plt.close()
print("Saved: d2_violin.png")

# Plot 8: Categorical features
cat_feats_d2 = ["Gender", "Smoking Status", "Diabetes", "Hypertension",
                "Dietary Habits", "Employment Status"]
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for ax, feat in zip(axes.flatten(), cat_feats_d2):
    ct = pd.crosstab(df2[feat], df2["Diagnosis"], normalize="index") * 100
    ct.columns = ["No Alzheimer's", "Alzheimer's"]
    ct.plot(kind="bar", stacked=True, ax=ax, color=["#2ecc71", "#e74c3c"], edgecolor="black", alpha=0.85)
    ax.set_title(f"{feat} vs Diagnosis", fontweight='bold')
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("")
    ax.legend(loc="upper right", fontsize=8)
    ax.tick_params(axis='x', rotation=30)
plt.suptitle("Dataset 2: Categorical Features vs Diagnosis", fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d2_categorical_bars.png"), bbox_inches="tight")
plt.close()
print("Saved: d2_categorical_bars.png")

# Plot 9: Country-based comparison
country_diag = df2.groupby("Country")["Diagnosis"].agg(["mean", "count"]).reset_index()
country_diag.columns = ["Country", "AlzRate", "Count"]
country_diag = country_diag[country_diag["Count"] >= 100].sort_values("AlzRate", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(country_diag["Country"], country_diag["AlzRate"] * 100,
               color=sns.color_palette("RdYlGn_r", len(country_diag)), edgecolor="black", alpha=0.85)
ax.set_xlabel("Alzheimer's Diagnosis Rate (%)")
ax.set_title("Dataset 2: Top 15 Countries by Alzheimer's Diagnosis Rate (min 100 patients)",
             fontsize=13, fontweight='bold')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d2_country_rates.png"), bbox_inches="tight")
plt.close()
print("Saved: d2_country_rates.png")

# Plot 10: Pair plot (sampled)
pairplot_feats_d2 = ["Age", "Cognitive Test Score", "BMI", "Education Level", "Diagnosis"]
g2 = sns.pairplot(df2[pairplot_feats_d2].sample(3000, random_state=42), hue="Diagnosis",
                  palette=["#2ecc71", "#e74c3c"], diag_kind="kde", plot_kws={"alpha": 0.3, "s": 10})
g2.figure.suptitle("Dataset 2: Pair Plot of Key Features (3000 sample)", y=1.02, fontweight='bold')
g2.savefig(os.path.join(PLOTS_DIR, "d2_pairplot.png"), bbox_inches="tight")
plt.close()
print("Saved: d2_pairplot.png")

# ============ 1.4 Correlation Heatmaps ============
fig, ax = plt.subplots(figsize=(18, 14))
corr1 = df1.select_dtypes(include=[np.number]).corr()
mask = np.triu(np.ones_like(corr1, dtype=bool))
sns.heatmap(corr1, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            ax=ax, square=True, linewidths=0.5, annot_kws={"size": 7}, vmin=-1, vmax=1)
ax.set_title("Dataset 1: Correlation Heatmap", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d1_correlation.png"), bbox_inches="tight")
plt.close()
print("Saved: d1_correlation.png")

fig, ax = plt.subplots(figsize=(10, 8))
corr2 = df2.select_dtypes(include=[np.number]).corr()
mask2 = np.triu(np.ones_like(corr2, dtype=bool))
sns.heatmap(corr2, mask=mask2, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            ax=ax, square=True, linewidths=0.5, annot_kws={"size": 9}, vmin=-1, vmax=1)
ax.set_title("Dataset 2: Correlation Heatmap", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "d2_correlation.png"), bbox_inches="tight")
plt.close()
print("Saved: d2_correlation.png")

# Save correlation info
target_corr_d1 = corr1["Diagnosis"].drop("Diagnosis").abs().sort_values(ascending=False)
target_corr_d2 = corr2["Diagnosis"].drop("Diagnosis").abs().sort_values(ascending=False)
corr_info = {
    "dataset1_top_corr": target_corr_d1.head(10).to_dict(),
    "dataset2_top_corr": target_corr_d2.head(10).to_dict()
}
with open(os.path.join(PLOTS_DIR, "correlation_info.json"), "w") as f:
    json.dump(corr_info, f, indent=2)

print(f"\nDataset 1 - Top correlations with Diagnosis:")
print(target_corr_d1.head(10).to_string())
print(f"\nDataset 2 - Top correlations with Diagnosis:")
print(target_corr_d2.head(10).to_string())

print("\n=== PART 1 COMPLETE ===")
