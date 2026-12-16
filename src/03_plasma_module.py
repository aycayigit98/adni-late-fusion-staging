#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 12 21:23:20 2026

@author: Ayça Yiğit
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 26 15:21:42 2026

@author: Ayça Yiğit
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Biomarker OvR Score Generator v2 — Improved
=============================================
Improvements over v1:
1. Log transformations of skewed biomarkers (pT217, NfL, GFAP, AB42, AB40)
   — plasma concentrations are right-skewed; log makes differences
     between CN/EMCI/LMCI more visible to the model
2. Two new clinically meaningful ratios:
   - pT217/NfL: AD-specific tau vs general neurodegeneration
   - GFAP/NfL:  neuroinflammation vs neurodegeneration balance
3. Hyperparameter search (RandomizedSearchCV)
4. BIO availability flag (missingness indicator for fusion)

Input : UPENN_PLASMA_FUJIREBIO_QUANTERIX_08Jan2026.csv
        ADNIMERGE_11Nov2025.csv
Output: biomarker_ovr_scores.csv + 7 figures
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

PLASMA_PATH = os.path.join(DATA_DIR, "UPENN_PLASMA_FUJIREBIO_QUANTERIX_08Jan2026.csv")
ADNI_PATH   = os.path.join(DATA_DIR, "ADNIMERGE_11Nov2025.csv")
OUT_DIR     = os.path.join(RESULTS_DIR, "plasma_module")
OUT_SCORES  = os.path.join(SCORES_DIR, "biomarker_ovr_scores.csv")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_SCORES), exist_ok=True)

RANDOM_STATE = 42
N_SPLITS     = 5
TARGET_NAMES = ["CN", "EMCI", "LMCI", "AD"]
COLORS       = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]
BAD_PREFIX   = "381_S_"

PLASMA_FEATURES = [
    "pT217_F",
    "AB42_F",
    "AB42_AB40_F",
    "pT217_AB42_F",
    "NfL_Q",
    "GFAP_Q",
]

FEATURE_LABELS = {
    "pT217_F":          "pT217 (Tau)",
    "AB42_F":           "Amyloid Beta-42",
    "AB42_AB40_F":      "AB42/AB40 Ratio",
    "pT217_AB42_F":     "pT217/AB42 Ratio",
    "NfL_Q":            "NfL (Neurodegeneration)",
    "GFAP_Q":           "GFAP (Neuroinflammation)",
    "log_pT217":        "log(pT217)*",
    "log_NfL":          "log(NfL)*",
    "log_GFAP":         "log(GFAP)*",
    "log_AB42":         "log(AB42)*",
    "log_AB40":         "log(AB40)*",
    "pT217_NfL_ratio":  "pT217/NfL Ratio*",
    "GFAP_NfL_ratio":   "GFAP/NfL Ratio*",
    "bio_available":    "BIO Available (flag)",
}

# =========================
# LOAD & CLEAN PLASMA
# =========================
print("Loading plasma data...")
plasma = pd.read_csv(PLASMA_PATH, low_memory=False)
print(f"Raw plasma rows: {len(plasma)}")

if "PTID" in plasma.columns:
    bad = plasma["PTID"].astype(str).str.startswith(BAD_PREFIX)
    if bad.sum() > 0:
        print(f"Removing {bad.sum()} rows with bad PTID ({BAD_PREFIX})")
        plasma = plasma[~bad].copy()

plasma = plasma[plasma["VISCODE"].astype(str) == "bl"].copy()
plasma = plasma.drop_duplicates(subset=["RID"], keep="first").copy()
print(f"Plasma baseline unique patients: {len(plasma)}")

# =========================
# LOAD ADNIMERGE
# =========================
print("\nLoading ADNIMERGE...")
adni = pd.read_csv(ADNI_PATH, low_memory=False)
bl   = adni[(adni["VISCODE"].astype(str) == "bl") &
            (adni["DX_bl"].isin(["CN","EMCI","LMCI","AD"]))].copy()
bl   = bl[["RID","DX_bl"]].drop_duplicates(subset=["RID"]).copy()
print(f"ADNIMERGE 4-class baseline patients: {len(bl)}")

# =========================
# ADD AVAILABILITY FLAG TO ALL PATIENTS
# Before merging — marks who has plasma data
# =========================
bl["bio_available"] = bl["RID"].isin(plasma["RID"]).astype(int)
print(f"\nPatients WITH plasma : {bl['bio_available'].sum()}")
print(f"Patients WITHOUT plasma: {(bl['bio_available']==0).sum()}")

# =========================
# MERGE — keep only patients with plasma
# =========================
df = plasma.merge(bl, on="RID", how="inner")
print(f"\nAfter merging plasma + labels: {len(df)} patients")
print("Class distribution:")
print(df["DX_bl"].value_counts())

# =========================
# FEATURE CLEANING
# =========================
for col in PLASMA_FEATURES:
    if col in df.columns:
        bad_vals = (df[col] <= 0) | (~np.isfinite(df[col]))
        if bad_vals.sum() > 0:
            print(f"[WARN] {col}: {bad_vals.sum()} non-positive values → NaN")
            df.loc[bad_vals, col] = np.nan

before = len(df)
df = df.dropna(subset=PLASMA_FEATURES).copy()
print(f"\nAfter complete-case filter: {len(df)} patients (dropped {before - len(df)})")

df = df.drop_duplicates(subset=["RID"]).reset_index(drop=True)
assert df["RID"].nunique() == len(df), "Duplicate RIDs found!"
print(f"\nFinal dataset: {len(df)} patients")
print(df["DX_bl"].value_counts())
print("RID uniqueness check passed.")

# =========================
# FEATURE ENGINEERING
# =========================
# Log transforms — reduce right-skew in concentration data
log_map = {
    "pT217_F": "log_pT217",
    "NfL_Q":   "log_NfL",
    "GFAP_Q":  "log_GFAP",
    "AB42_F":  "log_AB42",
    "AB40_F":  "log_AB40",
}
log_features = []
for src, dst in log_map.items():
    if src in df.columns:
        # Set negatives to NaN before log
        vals = df[src].copy()
        vals[vals <= 0] = np.nan
        df[dst] = np.log1p(vals)
        log_features.append(dst)

print(f"\nLog features added: {log_features}")

# New ratio features
ratio_features = []

if "pT217_F" in df.columns and "NfL_Q" in df.columns:
    # AD-specific tau vs general neurodegeneration
    # High ratio = AD-driven; low ratio = other cause
    df["pT217_NfL_ratio"] = df["pT217_F"] / (df["NfL_Q"] + 1e-8)
    ratio_features.append("pT217_NfL_ratio")

if "GFAP_Q" in df.columns and "NfL_Q" in df.columns:
    # Neuroinflammation vs neurodegeneration balance
    df["GFAP_NfL_ratio"] = df["GFAP_Q"] / (df["NfL_Q"] + 1e-8)
    ratio_features.append("GFAP_NfL_ratio")

print(f"New ratio features added: {ratio_features}")

ALL_FEATURES = PLASMA_FEATURES + log_features + ratio_features + ["bio_available"]

print(f"\n=== FEATURES ===")
print(f"Original plasma : {len(PLASMA_FEATURES)}")
print(f"Log transforms  : {len(log_features)}")
print(f"New ratios      : {len(ratio_features)}")
print(f"Availability flag: 1")
print(f"Total           : {len(ALL_FEATURES)}")
print("Note: APOE4 excluded — missingness not confirmed random, dataset too small to drop further")

print("\nFeature coverage:")
for col in ALL_FEATURES:
    n = df[col].notna().sum()
    print(f"  {col}: {n}/{len(df)} ({100*n/len(df):.1f}%)")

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
print("\n=== HYPERPARAMETER SEARCH (this may take 2-4 minutes) ===")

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
    "model__n_estimators":     [100, 200, 300, 400],
    "model__max_depth":        [2, 3, 4, 5],
    "model__learning_rate":    [0.01, 0.03, 0.05, 0.1],
    "model__subsample":        [0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.7, 0.8, 0.9],
    "model__min_child_weight": [3, 5, 10, 15],
    "model__gamma":            [0, 0.1, 0.2, 0.5],
    "model__reg_alpha":        [0, 0.1, 0.5, 1.0],
    "model__reg_lambda":       [1, 2, 5, 10],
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
            bar.get_height() + 1, str(count),
            ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("Biomarker Module v2 — Patient Count per Class",
             fontsize=13, fontweight="bold")
ax.set_ylabel("Number of Patients")
ax.set_xlabel("Diagnosis")
ax.set_ylim(0, counts.max() * 1.18)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "bio_01_class_distribution.png"), dpi=300)
plt.show()
print("  Saved: bio_01_class_distribution.png")

# =========================
# FIGURE 7 — Correlation Heatmap (original features only)
# =========================
print("Plotting Figure 7: Correlation heatmap...")

corr_cols = PLASMA_FEATURES  # APOE4 excluded from analysis
corr = df[corr_cols].rename(columns=FEATURE_LABELS).corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    ax=ax, linewidths=0.5, linecolor="white",
    annot_kws={"size": 9}, square=True,
)
ax.set_title("Biomarker Correlation Matrix",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "bio_07_correlation_heatmap.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("  Saved: bio_07_correlation_heatmap.png")

# =========================
# FIGURE 2 — Feature Boxplots
# =========================
print("Plotting Figure 2: Feature boxplots by class...")

plot_features = PLASMA_FEATURES  # APOE4 excluded
n_cols = 3
n_rows = 2
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 8))
axes    = axes.flatten()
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
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.spines[["top","right"]].set_visible(False)

for j in range(len(plot_features), len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Plasma Biomarkers by Diagnostic Class",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "bio_02_feature_boxplots.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("  Saved: bio_02_feature_boxplots.png")

# =========================
# OvR TASKS
# =========================
tasks = {
    "BIO_cn_score":   {"positive": ["CN"],   "negative": ["EMCI","LMCI","AD"]},
    "BIO_emci_score": {"positive": ["EMCI"], "negative": ["CN",  "LMCI","AD"]},
    "BIO_lmci_score": {"positive": ["LMCI"], "negative": ["CN",  "EMCI","AD"]},
    "BIO_ad_score":   {"positive": ["AD"],   "negative": ["CN",  "EMCI","LMCI"]},
}

score_df    = df[["RID","DX_bl"]].copy()
score_df["VISCODE"] = "bl"
ovr_results = {}

print("\n=== ONE-VS-REST BIOMARKER MODELS ===")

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

score_cols_ordered = ["BIO_cn_score","BIO_emci_score",
                      "BIO_lmci_score","BIO_ad_score"]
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
    f"Biomarker Module v2 — Confusion Matrix (OOF)\n"
    f"Macro F1={macro_f1:.3f}  |  Kappa={kappa:.3f}  |  n={len(df)}",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "bio_03_confusion_matrix.png"), dpi=300)
plt.show()
print("  Saved: bio_03_confusion_matrix.png")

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
    "Biomarker Module v2 — Normalized Confusion Matrix (OOF)\n"
    "Each row sums to 1.0 (= recall per class)",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "bio_04_confusion_matrix_norm.png"), dpi=300)
plt.show()
print("  Saved: bio_04_confusion_matrix_norm.png")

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
ax.set_title("Biomarker Module v2 — One-vs-Rest ROC Curves (OOF)",
             fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "bio_05_roc_curves.png"), dpi=300)
plt.show()
print("  Saved: bio_05_roc_curves.png")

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
    "#9C27B0" if c == "bio_available"
    else "#FF9800" if "*" in FEATURE_LABELS.get(c, "")
    else "#2196F3"
    for c in importance_df["Feature"]
]

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(importance_df["Label"], importance_df["Importance"],
        color=bar_colors, edgecolor="white", linewidth=0.5)
ax.set_xlabel("XGBoost Feature Importance (gain)", fontsize=11)
ax.set_title("Biomarker Module v2 — Feature Importance\n"
             "(orange = engineered* | purple = availability flag)",
             fontsize=12, fontweight="bold")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "bio_06_feature_importance.png"), dpi=300)
plt.show()
print("  Saved: bio_06_feature_importance.png")

# =========================
# SAVE SCORES
# =========================
assert (score_df["VISCODE"] == "bl").all()
assert score_df["RID"].nunique() == len(score_df), "Duplicate RIDs!"

score_df.to_csv(OUT_SCORES, index=False)

print(f"\n=== DONE ===")
print(f"Biomarker scores saved : {OUT_SCORES}")
print(f"Shape                  : {score_df.shape}")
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