#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 26 16:13:33 2026

@author: Ayça Yiğit
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PET OvR Score Generator
========================
Generates 4-class one-vs-rest probability scores from
amyloid PET imaging data for multimodal fusion.

Input : UCBERKELEY_AMY_6MM_17Apr2026.csv (PET data)
        ADNIMERGE_11Nov2025.csv (for labels)
Output: pet_ovr_scores.csv + 6 figures

Features (7 total):
  SUMMARY_SUVR        — global amyloid SUVR (standardized uptake value ratio)
  CENTILOIDS          — tracer-independent amyloid load score (0-100+)
  COMPOSITE_REF_SUVR  — composite reference region SUVR
  TRACER_FBP          — one-hot: 1 if FBP tracer, 0 if FBB
  AMYLOID_STATUS      — binary: 1=amyloid positive, 0=negative
  suvr_centiloid_ratio — SUVR/CENTILOIDS interaction
  pet_available        — availability flag for fusion

Design:
- Baseline only (VISCODE2 == "bl"), one row per patient
- QC filter: keep only qc_flag == 2 (good quality scans)
- TRACER one-hot encoded (FBP vs FBB have different scales)
- CENTILOIDS already tracer-normalized but TRACER still useful
  for any residual calibration differences
- Hyperparameter search (RandomizedSearchCV)
- GroupKFold OOF cross_val_predict

Figures saved to OUT_DIR:
  pet_01_class_distribution.png
  pet_02_feature_boxplots.png
  pet_03_confusion_matrix.png
  pet_04_confusion_matrix_norm.png
  pet_05_roc_curves.png
  pet_06_feature_importance.png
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

PET_PATH   = os.path.join(DATA_DIR, "UCBERKELEY_AMY_6MM_17Apr2026.csv")
ADNI_PATH  = os.path.join(DATA_DIR, "ADNIMERGE_11Nov2025.csv")
OUT_DIR    = os.path.join(RESULTS_DIR, "pet_module")
OUT_SCORES = os.path.join(SCORES_DIR, "pet_ovr_scores.csv")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_SCORES), exist_ok=True)

RANDOM_STATE = 42
N_SPLITS     = 5
TARGET_NAMES = ["CN", "EMCI", "LMCI", "AD"]
COLORS       = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

FEATURE_LABELS = {
    "SUMMARY_SUVR":         "Summary SUVR",
    "CENTILOIDS":           "Centiloids",
    "COMPOSITE_REF_SUVR":   "Composite Ref SUVR",
    "TRACER_FBP":           "Tracer = FBP (vs FBB)",
    "AMYLOID_STATUS":       "Amyloid Status (0/1)",
    "suvr_centiloid_ratio": "SUVR/Centiloids Ratio*",
    "pet_available":        "PET Available (flag)",
}

# =========================
# LOAD PET DATA
# =========================
print("Loading PET data...")
pet = pd.read_csv(PET_PATH, low_memory=False)
print(f"Raw PET rows: {len(pet)}")
print(f"Unique RIDs: {pet['RID'].nunique()}")

# Baseline only
pet_bl = pet[pet["VISCODE2"].astype(str) == "bl"].copy()
pet_bl = pet_bl.drop_duplicates(subset=["RID"], keep="first").copy()
print(f"Baseline unique patients: {len(pet_bl)}")

# QC filter — keep only good quality scans
print(f"\nQC flag distribution:")
print(pet_bl["qc_flag"].value_counts())

before_qc = len(pet_bl)
pet_bl = pet_bl[pet_bl["qc_flag"] == 2].copy()
print(f"After QC filter (qc_flag==2): {len(pet_bl)} patients "
      f"(removed {before_qc - len(pet_bl)})")

# =========================
# LOAD ADNIMERGE LABELS
# =========================
print("\nLoading ADNIMERGE...")
adni = pd.read_csv(ADNI_PATH, low_memory=False)
bl   = adni[(adni["VISCODE"] == "bl") &
            (adni["DX_bl"].isin(["CN","EMCI","LMCI","AD"]))].copy()
bl   = bl[["RID","DX_bl"]].drop_duplicates(subset=["RID"]).copy()
print(f"ADNIMERGE 4-class baseline patients: {len(bl)}")

# Add PET availability flag to all patients
bl["pet_available"] = bl["RID"].isin(pet_bl["RID"]).astype(int)
print(f"\nPatients WITH PET   : {bl['pet_available'].sum()}")
print(f"Patients WITHOUT PET: {(bl['pet_available']==0).sum()}")

# =========================
# MERGE
# =========================
df = pet_bl.merge(bl, on="RID", how="inner")
print(f"\nAfter merging PET + labels: {len(df)} patients")
print("Class distribution:")
print(df["DX_bl"].value_counts())

assert df["RID"].nunique() == len(df), "Duplicate RIDs found!"
print("RID uniqueness check passed.")

# =========================
# FEATURE ENGINEERING
# =========================
# TRACER one-hot: FBP=1, FBB=0
# (simpler than full one-hot since only 2 tracers)
df["TRACER_FBP"] = (df["TRACER"].astype(str) == "FBP").astype(int)

# AMYLOID_STATUS: already binary 0/1, fill NaN with 0
if "AMYLOID_STATUS" in df.columns:
    df["AMYLOID_STATUS"] = pd.to_numeric(
        df["AMYLOID_STATUS"], errors="coerce"
    ).fillna(0).astype(int)

# SUVR/Centiloids ratio
# Captures the relationship between raw SUVR and the
# tracer-normalized Centiloid score — useful for detecting
# tracer calibration edge cases
if "SUMMARY_SUVR" in df.columns and "CENTILOIDS" in df.columns:
    df["suvr_centiloid_ratio"] = df["SUMMARY_SUVR"] / (
        df["CENTILOIDS"].abs() + 1e-5
    )

ALL_FEATURES = [
    "SUMMARY_SUVR",
    "CENTILOIDS",
    "COMPOSITE_REF_SUVR",
    "TRACER_FBP",
    "AMYLOID_STATUS",
    "suvr_centiloid_ratio",
    "pet_available",
]
ALL_FEATURES = [c for c in ALL_FEATURES if c in df.columns]

print(f"\n=== FEATURES ({len(ALL_FEATURES)}) ===")
for col in ALL_FEATURES:
    n = df[col].notna().sum()
    print(f"  {col}: {n}/{len(df)} ({100*n/len(df):.1f}%)")

# =========================
# MISSING DATA CHECK
# =========================
print("\n=== MISSING DATA ANALYSIS ===")
core_cols = ["SUMMARY_SUVR","CENTILOIDS","COMPOSITE_REF_SUVR"]
n_missing = df[core_cols].isna().any(axis=1).sum()
print(f"Patients missing any core PET feature: {n_missing}")
if n_missing > 0:
    df = df.dropna(subset=core_cols).copy()
    print(f"Dropped {n_missing} rows. Remaining: {len(df)}")

print("\nClass distribution after cleaning:")
print(df["DX_bl"].value_counts())

# =========================
# LABELS
# =========================
label_map   = {"CN": 0, "EMCI": 1, "LMCI": 2, "AD": 3}
df["label"] = df["DX_bl"].map(label_map)

X      = df[ALL_FEATURES].copy()
y      = df["label"].values
groups = df["RID"].values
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
    "model__min_child_weight": [1, 3, 5, 10],
    "model__gamma":            [0, 0.1, 0.2],
    "model__reg_alpha":        [0, 0.1, 0.5],
    "model__reg_lambda":       [1, 2, 5],
}

gkf       = GroupKFold(n_splits=N_SPLITS)
cv_splits = list(gkf.split(X, y, groups))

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

counts = df["DX_bl"].value_counts().reindex(TARGET_NAMES)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(TARGET_NAMES, counts.values, color=COLORS,
              edgecolor="white", linewidth=0.8)
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2, str(count),
            ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("PET Module — Patient Count per Class",
             fontsize=13, fontweight="bold")
ax.set_ylabel("Number of Patients")
ax.set_xlabel("Diagnosis")
ax.set_ylim(0, counts.max() * 1.15)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pet_01_class_distribution.png"), dpi=300)
plt.show()
print("  Saved: pet_01_class_distribution.png")

# =========================
# FIGURE 2 — Feature Boxplots
# =========================
print("Plotting Figure 2: Feature boxplots by class...")

plot_features = ["SUMMARY_SUVR", "CENTILOIDS", "COMPOSITE_REF_SUVR"]
plot_features = [c for c in plot_features if c in df.columns]

fig, axes = plt.subplots(1, len(plot_features),
                          figsize=(5 * len(plot_features), 5))
if len(plot_features) == 1:
    axes = [axes]
palette = dict(zip(TARGET_NAMES, COLORS))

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
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.spines[["top","right"]].set_visible(False)

fig.suptitle("PET Amyloid Features by Diagnostic Class\n"
             "(higher = more amyloid burden)",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pet_02_feature_boxplots.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("  Saved: pet_02_feature_boxplots.png")

# =========================
# OvR TASKS
# =========================
tasks = {
    "PET_cn_score":   {"positive": ["CN"],   "negative": ["EMCI","LMCI","AD"]},
    "PET_emci_score": {"positive": ["EMCI"], "negative": ["CN",  "LMCI","AD"]},
    "PET_lmci_score": {"positive": ["LMCI"], "negative": ["CN",  "EMCI","AD"]},
    "PET_ad_score":   {"positive": ["AD"],   "negative": ["CN",  "EMCI","LMCI"]},
}

score_df    = df[["RID","DX_bl"]].copy()
score_df["VISCODE"] = "bl"
ovr_results = {}

print("\n=== ONE-VS-REST PET MODELS ===")

for score_name, task in tasks.items():
    print(f"\n--- {score_name} ---")

    y_binary = df["DX_bl"].apply(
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

# =========================
# 4-CLASS EVALUATION
# =========================
print("\n=== 4-CLASS EVALUATION (OvR argmax) ===")

score_cols_ordered = ["PET_cn_score","PET_emci_score",
                      "PET_lmci_score","PET_ad_score"]
pred_matrix   = score_df[score_cols_ordered].values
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
    f"PET Module — Confusion Matrix (OOF)\n"
    f"Macro F1={macro_f1:.3f}  |  Kappa={kappa:.3f}  |  n={len(df)}",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pet_03_confusion_matrix.png"), dpi=300)
plt.show()
print("  Saved: pet_03_confusion_matrix.png")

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
    "PET Module — Normalized Confusion Matrix (OOF)\n"
    "Each row sums to 1.0 (= recall per class)",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pet_04_confusion_matrix_norm.png"), dpi=300)
plt.show()
print("  Saved: pet_04_confusion_matrix_norm.png")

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
ax.set_title("PET Module — One-vs-Rest ROC Curves (OOF)",
             fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pet_05_roc_curves.png"), dpi=300)
plt.show()
print("  Saved: pet_05_roc_curves.png")

# =========================
# FIGURE 6 — Feature Importance
# =========================
print("Plotting Figure 6: Feature importance...")

final_pipe = make_pipeline()
final_pipe.fit(X, y, model__sample_weight=sw)
importances = final_pipe.named_steps["model"].feature_importances_

importance_df = pd.DataFrame({
    "Feature":    ALL_FEATURES,
    "Label":      [FEATURE_LABELS.get(c, c) for c in ALL_FEATURES],
    "Importance": importances,
}).sort_values("Importance", ascending=True)

bar_colors = [
    "#9C27B0" if c == "pet_available"
    else "#FF9800" if "*" in FEATURE_LABELS.get(c, "")
    else "#2196F3"
    for c in importance_df["Feature"]
]

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(importance_df["Label"], importance_df["Importance"],
        color=bar_colors, edgecolor="white", linewidth=0.5)
ax.set_xlabel("XGBoost Feature Importance (gain)", fontsize=11)
ax.set_title("PET Module — Feature Importance\n"
             "(orange = engineered* | purple = availability flag)",
             fontsize=12, fontweight="bold")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pet_06_feature_importance.png"), dpi=300)
plt.show()
print("  Saved: pet_06_feature_importance.png")

# =========================
# SAVE SCORES
# =========================
assert (score_df["VISCODE"] == "bl").all()
assert score_df["RID"].nunique() == len(score_df), "Duplicate RIDs!"

score_df.to_csv(OUT_SCORES, index=False)

print(f"\n=== DONE ===")
print(f"PET scores saved : {OUT_SCORES}")
print(f"Shape            : {score_df.shape}")
print(f"\nSummary:")
print(f"  Patients          : {len(df)}")
print(f"  Macro F1          : {macro_f1:.4f}")
print(f"  Balanced Accuracy : {bal_acc:.4f}")
print(f"  Cohen Kappa       : {kappa:.4f}")
print(f"\nOvR ROC-AUC:")
for score_name, res in ovr_results.items():
    print(f"  {res['class']:5s}: {res['auc']:.4f}")
print(f"\nScore ranges (should all be 0-1):")
print(score_df[score_cols_ordered].describe().round(3))
print(f"\nPreview:")
print(score_df.head())
print(f"\nAll figures saved to: {OUT_DIR}")