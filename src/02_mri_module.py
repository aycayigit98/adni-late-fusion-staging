#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 12 20:01:47 2026

@author: Ayça Yiğit
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 26 15:09:15 2026

@author: Ayça Yiğit
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MRI OvR Score Generator v2 — Improved
=======================================
Improvements over v1:
1. Four additional cross-region ratio features
2. MRI availability flag (missingness indicator)
3. Hyperparameter search (RandomizedSearchCV)
4. Missing data analysis
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import (
    GroupKFold, cross_val_predict, cross_val_score,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, f1_score, cohen_kappa_score,
    balanced_accuracy_score
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# =========================
# PATHS
# =========================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

ADNI_PATH  = os.path.join(DATA_DIR, "ADNIMERGE_11Nov2025.csv")
OUT_DIR    = os.path.join(RESULTS_DIR, "mri_module")
OUT_SCORES = os.path.join(SCORES_DIR, "mri_ovr_scores.csv")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_SCORES), exist_ok=True)

RANDOM_STATE = 42
N_SPLITS     = 5
TARGET_NAMES = ["CN", "EMCI", "LMCI", "AD"]
COLORS       = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

RAW_FEATURES = [
    "Hippocampus", "Ventricles", "WholeBrain",
    "Entorhinal", "MidTemp", "Fusiform", "ICV",
]

FEATURE_LABELS = {
    "Hippocampus":          "Hippocampus (mm³)",
    "Ventricles":           "Ventricles (mm³)",
    "WholeBrain":           "Whole Brain (mm³)",
    "Entorhinal":           "Entorhinal Cortex (mm³)",
    "MidTemp":              "Middle Temporal (mm³)",
    "Fusiform":             "Fusiform Gyrus (mm³)",
    "ICV":                  "Intracranial Volume (mm³)",
    "hipp_icv_ratio":       "Hippocampus/ICV*",
    "vent_icv_ratio":       "Ventricles/ICV*",
    "brain_icv_ratio":      "WholeBrain/ICV*",
    "entor_icv_ratio":      "Entorhinal/ICV*",
    "midtemp_icv_ratio":    "MidTemporal/ICV*",
    "fusiform_icv_ratio":   "Fusiform/ICV*",
    "hipp_brain_ratio":     "Hippocampus/WholeBrain*",
    "vent_brain_ratio":     "Ventricles/WholeBrain*",
    "entor_hipp_ratio":     "Entorhinal/Hippocampus*",
    "medial_temporal_icv":  "MedialTemporal/ICV*",
    "mri_available":        "MRI Available (flag)",
}

# =========================
# LOAD & FILTER
# =========================
print("Loading ADNIMERGE...")
df = pd.read_csv(ADNI_PATH, low_memory=False)
df = df[df["VISCODE"].astype(str) == "bl"].copy()
df = df[df["DX_bl"].isin(["CN","EMCI","LMCI","AD"])].copy()
df = df.reset_index(drop=True)

print(f"Baseline 4-class patients: {len(df)}")
print(df["DX_bl"].value_counts())
assert df["RID"].nunique() == len(df), "Duplicate RIDs found!"
print("RID uniqueness check passed.")

available = [c for c in RAW_FEATURES if c in df.columns]

# =========================
# MISSING DATA ANALYSIS
# =========================
print("\n=== MISSING DATA ANALYSIS ===")
has_mri     = df["Hippocampus"].notna()
missing_mri = ~has_mri

print(f"Patients WITH MRI   : {has_mri.sum()}")
print(f"Patients WITHOUT MRI: {missing_mri.sum()}")

print("\nClass proportions — WITH MRI:")
print((df[has_mri]["DX_bl"].value_counts() /
       has_mri.sum() * 100).round(1))
print("\nClass proportions — WITHOUT MRI:")
print((df[missing_mri]["DX_bl"].value_counts() /
       missing_mri.sum() * 100).round(1))

# Fixed: use round() function instead of .round() method on float
mmse_with    = df[has_mri]["MMSE"].mean()
mmse_without = df[missing_mri]["MMSE"].mean()
print(f"\nMMSE mean — WITH MRI   : {round(float(mmse_with), 2)}")
print(f"MMSE mean — WITHOUT MRI: {round(float(mmse_without), 2)}")
print("\nNote: patients WITHOUT MRI have more LMCI/AD and fewer CN")
print("This means missingness is not random — sicker patients more")
print("likely to be missing MRI. We add a missingness flag feature")
print("so the model can learn to be less confident when MRI is imputed.")

# =========================
# MRI AVAILABILITY FLAG
# 1 = MRI was actually measured, 0 = imputed
# This lets the model know when to trust MRI features less
# =========================
df["mri_available"] = has_mri.astype(int)

# =========================
# FEATURE ENGINEERING
# =========================
# ICV ratios — correct for head size
if "ICV" in df.columns:
    ratio_map = {
        "Hippocampus": "hipp_icv_ratio",
        "Ventricles":  "vent_icv_ratio",
        "WholeBrain":  "brain_icv_ratio",
        "Entorhinal":  "entor_icv_ratio",
        "MidTemp":     "midtemp_icv_ratio",
        "Fusiform":    "fusiform_icv_ratio",
    }
    for col, ratio_col in ratio_map.items():
        if col in df.columns:
            df[ratio_col] = df[col] / (df["ICV"] + 1e-5)
    icv_ratios = [v for k, v in ratio_map.items() if k in df.columns]
else:
    icv_ratios = []

# Cross-region ratios — capture relative atrophy patterns
cross_ratios = []

if "Hippocampus" in df.columns and "WholeBrain" in df.columns:
    df["hipp_brain_ratio"] = df["Hippocampus"] / (df["WholeBrain"] + 1e-5)
    cross_ratios.append("hipp_brain_ratio")

if "Ventricles" in df.columns and "WholeBrain" in df.columns:
    df["vent_brain_ratio"] = df["Ventricles"] / (df["WholeBrain"] + 1e-5)
    cross_ratios.append("vent_brain_ratio")

if "Entorhinal" in df.columns and "Hippocampus" in df.columns:
    df["entor_hipp_ratio"] = df["Entorhinal"] / (df["Hippocampus"] + 1e-5)
    cross_ratios.append("entor_hipp_ratio")

if "Hippocampus" in df.columns and "Entorhinal" in df.columns and "ICV" in df.columns:
    df["medial_temporal_icv"] = (df["Hippocampus"] + df["Entorhinal"]) / (df["ICV"] + 1e-5)
    cross_ratios.append("medial_temporal_icv")

ALL_FEATURES = available + icv_ratios + cross_ratios + ["mri_available"]

print(f"\n=== FEATURES ===")
print(f"Raw volumetrics    : {len(available)}")
print(f"ICV ratios         : {len(icv_ratios)}")
print(f"Cross-region ratios: {len(cross_ratios)}")
print(f"Availability flag  : 1")
print(f"Total              : {len(ALL_FEATURES)}")

# =========================
# LABELS
# =========================
label_map   = {"CN": 0, "EMCI": 1, "LMCI": 2, "AD": 3}
df["label"] = df["DX_bl"].map(label_map)

# =========================
# SPLIT: REAL MRI vs MISSING MRI
# Only train and generate OOF scores for patients with real MRI data.
# Patients without MRI (mri_available=0) will NOT get MRI scores —
# the fusion model will handle them via the mri_available=0 flag
# and KNN imputation from NP scores.
# This avoids generating fake scores from imputed FreeSurfer values.
# =========================
df_real    = df[df["mri_available"] == 1].copy().reset_index(drop=True)
df_missing = df[df["mri_available"] == 0].copy().reset_index(drop=True)

print(f"\nPatients WITH real MRI   : {len(df_real)}")
print(f"Patients WITHOUT real MRI: {len(df_missing)}")
print("Model will be trained and scored on real MRI patients only.")
print("Missing MRI patients will receive NaN scores → handled by fusion KNN.")

X      = df_real[ALL_FEATURES].copy()
y      = df_real["label"].values
groups = df_real["RID"].values
sw     = compute_sample_weight(class_weight="balanced", y=y)

# =========================
# HYPERPARAMETER SEARCH
# =========================
print("\n=== HYPERPARAMETER SEARCH (this may take 3-5 minutes) ===")

base_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
    ("model",   XGBClassifier(
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ))
])

param_dist = {
    "model__n_estimators":     [200, 300, 400, 500],
    "model__max_depth":        [3, 4, 5, 6],
    "model__learning_rate":    [0.01, 0.03, 0.05, 0.1],
    "model__subsample":        [0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.7, 0.8, 0.9],
    "model__min_child_weight": [1, 3, 5],
    "model__gamma":            [0, 0.1, 0.2],
    "model__reg_alpha":        [0, 0.1, 0.5],
    "model__reg_lambda":       [1, 2, 5],
}

gkf       = GroupKFold(n_splits=N_SPLITS)
cv_splits = list(gkf.split(X, y, groups))  # only real MRI patients

search = RandomizedSearchCV(
    base_pipe,
    param_dist,
    n_iter=40,
    cv=cv_splits,
    scoring="f1_macro",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    refit=True,
)
search.fit(X, y)

print(f"\nBest params : {search.best_params_}")
print(f"Best CV F1  : {search.best_score_:.4f}")

best_params = {k.replace("model__", ""): v
               for k, v in search.best_params_.items()}

def make_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   XGBClassifier(
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **best_params,
        ))
    ])

cv_scores = cross_val_score(
    make_pipeline(), X, y,
    cv=cv_splits,
    scoring="f1_macro",
    fit_params={"model__sample_weight": sw},
    n_jobs=-1,
)
print(f"\nCV Macro F1 with best params + sample weights:")
print(f"  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Fold scores: {cv_scores.round(4)}")

# =========================
# FIGURE 1 — Class Distribution
# =========================
print("\nPlotting Figure 1: Class distribution...")

counts = df_real["DX_bl"].value_counts().reindex(TARGET_NAMES)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(TARGET_NAMES, counts.values, color=COLORS,
              edgecolor="white", linewidth=0.8)
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5, str(count),
            ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title(f"MRI Module — Patient Count per Class (real MRI only, n={len(df_real)})",
             fontsize=12, fontweight="bold")
ax.set_ylabel("Number of Patients")
ax.set_xlabel("Diagnosis")
ax.set_ylim(0, counts.max() * 1.15)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mri_01_class_distribution.png"), dpi=300)
plt.show()
print("  Saved: mri_01_class_distribution.png")

# =========================
# FIGURE 2 — Feature Boxplots
# =========================
print("Plotting Figure 2: Feature boxplots by class...")

plot_features = [c for c in available if c != "ICV"]
n_cols = 3
n_rows = int(np.ceil(len(plot_features) / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
axes      = axes.flatten()
palette   = dict(zip(TARGET_NAMES, COLORS))

for i, col in enumerate(plot_features):
    ax = axes[i]
    plot_df = df[["DX_bl", col]].dropna().copy()
    plot_df["DX_bl"] = pd.Categorical(
        plot_df["DX_bl"], categories=TARGET_NAMES, ordered=True
    )
    sns.boxplot(
        data=plot_df, x="DX_bl", y=col,
        palette=palette, ax=ax, order=TARGET_NAMES,
        flierprops=dict(marker="o", markersize=2, alpha=0.4),
        linewidth=1.2,
    )
    ax.set_title(FEATURE_LABELS.get(col, col),
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Volume (mm³)")
    ax.spines[["top","right"]].set_visible(False)

for j in range(len(plot_features), len(axes)):
    axes[j].set_visible(False)

fig.suptitle("MRI Volumetric Features by Diagnostic Class\n"
             "(lower volume = more atrophy)",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mri_02_feature_boxplots.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("  Saved: mri_02_feature_boxplots.png")

# =========================
# OvR TASKS
# =========================
tasks = {
    "MRI_cn_score":   {"positive": ["CN"],   "negative": ["EMCI","LMCI","AD"]},
    "MRI_emci_score": {"positive": ["EMCI"], "negative": ["CN",  "LMCI","AD"]},
    "MRI_lmci_score": {"positive": ["LMCI"], "negative": ["CN",  "EMCI","AD"]},
    "MRI_ad_score":   {"positive": ["AD"],   "negative": ["CN",  "EMCI","LMCI"]},
}

# Score df for real MRI patients only
score_df    = df_real[["RID","DX_bl"]].copy()
score_df["VISCODE"] = "bl"
ovr_results = {}

print("\n=== ONE-VS-REST MRI MODELS (real MRI patients only) ===")

for score_name, task in tasks.items():
    print(f"\n--- {score_name} ---")

    y_binary = df_real["DX_bl"].apply(
        lambda x: 1 if x in task["positive"] else 0
    ).values

    pos = int(y_binary.sum())
    neg = int((1 - y_binary).sum())
    print(f"  Positive ({task['positive']}): {pos}  |  Negative: {neg}")

    sw_binary   = compute_sample_weight(class_weight="balanced", y=y_binary)
    pipe        = make_pipeline()

    oof_probs = cross_val_predict(
        pipe, X, y_binary,
        cv=gkf.split(X, y_binary, groups),
        method="predict_proba",
        fit_params={"model__sample_weight": sw_binary},
        n_jobs=-1,
    )[:, 1]

    y_pred      = (oof_probs >= 0.5).astype(int)
    task_auc    = roc_auc_score(y_binary, oof_probs)
    fpr, tpr, _ = roc_curve(y_binary, oof_probs)

    print(f"  OOF ROC-AUC: {task_auc:.4f}")
    print(classification_report(
        y_binary, y_pred,
        target_names=["negative","positive"],
        digits=3, zero_division=0
    ))

    score_df[score_name]    = oof_probs
    ovr_results[score_name] = {
        "fpr": fpr, "tpr": tpr, "auc": task_auc,
        "class": task["positive"][0],
    }

# Add missing MRI patients with NaN scores
# Fusion will handle these via mri_available=0 flag and KNN imputation
missing_score_df = df_missing[["RID","DX_bl"]].copy()
missing_score_df["VISCODE"] = "bl"
for score_name in tasks.keys():
    missing_score_df[score_name] = np.nan  # honest: no real MRI score

score_df = pd.concat([score_df, missing_score_df], axis=0).reset_index(drop=True)
print(f"\nFinal score_df shape: {score_df.shape}")
print(f"  Real MRI patients (with scores): {(~score_df['MRI_cn_score'].isna()).sum()}")
print(f"  Missing MRI patients (NaN scores): {score_df['MRI_cn_score'].isna().sum()}")

# =========================
# 4-CLASS EVALUATION
# =========================
print("\n=== 4-CLASS EVALUATION (OvR argmax, real MRI patients only) ===")

score_cols_ordered = ["MRI_cn_score","MRI_emci_score",
                      "MRI_lmci_score","MRI_ad_score"]

# Evaluate only on real MRI patients (no NaN scores)
score_df_real = score_df[score_df["MRI_cn_score"].notna()].copy()
pred_matrix   = score_df_real[score_cols_ordered].values
y_pred_4class = np.argmax(pred_matrix, axis=1)

macro_f1 = f1_score(y, y_pred_4class, average="macro")
kappa    = cohen_kappa_score(y, y_pred_4class)
bal_acc  = balanced_accuracy_score(y, y_pred_4class)

print(f"Macro F1          : {macro_f1:.4f}")
print(f"Balanced Accuracy : {bal_acc:.4f}")
print(f"Cohen Kappa       : {kappa:.4f}")
print("\nClassification Report:")
print(classification_report(y, y_pred_4class,
                            target_names=TARGET_NAMES, digits=3))

cm      = confusion_matrix(y, y_pred_4class)
cm_norm = confusion_matrix(y, y_pred_4class, normalize="true")
print(f"Evaluation on {len(df_real)} patients with real MRI data.")
print("Confusion Matrix (counts):")
print(cm)

# =========================
# FIGURE 3 — Confusion Matrix (counts)
# =========================
print("\nPlotting Figure 3: Confusion matrix (counts)...")

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES,
            ax=ax, linewidths=0.5, linecolor="white",
            annot_kws={"size": 13, "weight": "bold"})
ax.set_xlabel("Predicted Class", fontsize=11)
ax.set_ylabel("True Class", fontsize=11)
ax.set_title(
    f"MRI Module — Confusion Matrix (OOF, real MRI only)\n"
    f"Macro F1={macro_f1:.3f}  |  Kappa={kappa:.3f}  |  n={len(df_real)}",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mri_03_confusion_matrix.png"), dpi=300)
plt.show()
print("  Saved: mri_03_confusion_matrix.png")

# =========================
# FIGURE 4 — Confusion Matrix (normalized)
# =========================
print("Plotting Figure 4: Confusion matrix (normalized)...")

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES,
            ax=ax, linewidths=0.5, linecolor="white",
            vmin=0, vmax=1,
            annot_kws={"size": 13, "weight": "bold"})
ax.set_xlabel("Predicted Class", fontsize=11)
ax.set_ylabel("True Class", fontsize=11)
ax.set_title(
    "MRI Module — Normalized Confusion Matrix (OOF)\n"
    "Each row sums to 1.0 (= recall per class)",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mri_04_confusion_matrix_norm.png"), dpi=300)
plt.show()
print("  Saved: mri_04_confusion_matrix_norm.png")

# =========================
# FIGURE 5 — ROC Curves
# =========================
print("Plotting Figure 5: ROC curves...")

fig, ax = plt.subplots(figsize=(7, 6))
for (score_name, res), color in zip(ovr_results.items(), COLORS):
    ax.plot(res["fpr"], res["tpr"], lw=2, color=color,
            label=f"{res['class']} vs rest  (AUC = {res['auc']:.3f})")
ax.plot([0,1],[0,1],"k--",lw=1,alpha=0.5,label="Random classifier")
ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("MRI Module — One-vs-Rest ROC Curves (OOF)",
             fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mri_05_roc_curves.png"), dpi=300)
plt.show()
print("  Saved: mri_05_roc_curves.png")

# =========================
# FIGURE 6 — Feature Importance
# =========================
print("Plotting Figure 6: Feature importance...")

final_pipe = make_pipeline()
final_pipe.fit(X, y, model__sample_weight=sw)  # X, y are real MRI patients only
importances = final_pipe.named_steps["model"].feature_importances_

importance_df = pd.DataFrame({
    "Feature":    ALL_FEATURES,
    "Label":      [FEATURE_LABELS.get(c, c) for c in ALL_FEATURES],
    "Importance": importances,
}).sort_values("Importance", ascending=True)

bar_colors = [
    "#FF9800" if "*" in FEATURE_LABELS.get(c, "")
    else "#9C27B0" if c == "mri_available"
    else "#2196F3"
    for c in importance_df["Feature"]
]

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(importance_df["Label"], importance_df["Importance"],
        color=bar_colors, edgecolor="white", linewidth=0.5)
ax.set_xlabel("XGBoost Feature Importance (gain)", fontsize=11)
ax.set_title("MRI Module — Feature Importance\n"
             "(orange = engineered ratios* | purple = availability flag)",
             fontsize=12, fontweight="bold")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mri_06_feature_importance.png"), dpi=300)
plt.show()
print("  Saved: mri_06_feature_importance.png")

# =========================
# SAVE SCORES
# =========================
assert (score_df["VISCODE"] == "bl").all()
assert score_df["RID"].nunique() == len(score_df), "Duplicate RIDs!"
# NaN scores are expected for missing MRI patients — this is intentional
n_nan = score_df["MRI_cn_score"].isna().sum()
print(f"\nNaN scores (missing MRI patients): {n_nan} — will be handled by fusion KNN")

score_df.to_csv(OUT_SCORES, index=False)

print(f"\n=== DONE ===")
print(f"MRI scores saved : {OUT_SCORES}")
print(f"Shape            : {score_df.shape}")
print(f"\nSummary:")
print(f"  Total patients in output   : {len(score_df)}")
print(f"  Real MRI patients (scored) : {len(df_real)}")
print(f"  Missing MRI (NaN scores)   : {len(df_missing)}")
print(f"  Macro F1 (real MRI only)   : {macro_f1:.4f}")
print(f"  Balanced Accuracy          : {bal_acc:.4f}")
print(f"  Cohen Kappa                : {kappa:.4f}")
print(f"\nOvR ROC-AUC:")
for score_name, res in ovr_results.items():
    print(f"  {res['class']:5s}: {res['auc']:.4f}")
print(f"\nScore ranges (should all be 0-1):")
print(score_df[score_cols_ordered].describe().round(3))
print(f"\nPreview:")
print(score_df.head())
print(f"\nAll figures saved to: {OUT_DIR}")