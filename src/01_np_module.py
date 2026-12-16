#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 12 21:14:27 2026

@author: Ayça Yiğit
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NP Score Generator — Clean Version with Visualizations
=======================================================
Generates 4-class one-vs-rest probability scores from
neuropsychological test data (ADNIMERGE) for multimodal fusion.

Input : ADNIMERGE_11Nov2025.csv
Output: neuropsych_scores.csv + 6 figures

Figures produced:
  1. np_01_class_distribution.png   — patient counts per class
  2. np_02_feature_boxplots.png     — each feature by class (shows separation)
  3. np_03_confusion_matrix.png     — raw counts
  4. np_04_confusion_matrix_norm.png — row-normalized (recall per class)
  5. np_05_roc_curves.png           — OvR ROC curves for all 4 tasks
  6. np_06_feature_importance.png   — XGBoost feature importance
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve, auc,
    confusion_matrix, f1_score, cohen_kappa_score,
    balanced_accuracy_score
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# =========================
# PATHS — edit these
# =========================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

ADNI_PATH  = os.path.join(DATA_DIR, "ADNIMERGE_11Nov2025.csv")
OUT_DIR    = os.path.join(RESULTS_DIR, "np_module")
OUT_SCORES = os.path.join(SCORES_DIR, "neuropsych_scores.csv")

os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS     = 5
TARGET_NAMES = ["CN", "EMCI", "LMCI", "AD"]
COLORS       = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]  # blue, green, orange, red

# =========================
# LOAD & FILTER
# =========================
print("Loading ADNIMERGE...")
df = pd.read_csv(ADNI_PATH, low_memory=False)
df = df[df["VISCODE"].astype(str) == "bl"].copy()
df = df[df["DX_bl"].isin(["CN", "EMCI", "LMCI", "AD"])].copy()
df = df.reset_index(drop=True)

print(f"Baseline 4-class rows: {df.shape[0]}")
print(df["DX_bl"].value_counts())

assert df["RID"].nunique() == len(df), "Duplicate RIDs found at baseline!"
print("RID uniqueness check passed.")

# =========================
# FEATURES
# =========================
BASE_FEATURES = [
    "MMSE",
    "ADAS13",
    "CDRSB",
    #"CDGLOBAL",
    "FAQ",
    "RAVLT_immediate",
    "RAVLT_learning",
    "RAVLT_perc_forgetting",
    "LDELTOTAL",
    "TRABSCOR",
]

available = [c for c in BASE_FEATURES if c in df.columns]
missing   = [c for c in BASE_FEATURES if c not in df.columns]
if missing:
    print(f"[WARN] Features not found in ADNIMERGE: {missing}")
print(f"\nUsing {len(available)} base features: {available}")

print("\nFeature coverage:")
for col in available:
    n = df[col].notna().sum()
    print(f"  {col}: {n}/{len(df)} ({100*n/len(df):.1f}%)")

# =========================
# CLINICAL FEATURE ENGINEERING
# =========================
def add_clinical_features(df):
    df = df.copy()
    if "ADAS13" in df.columns and "MMSE" in df.columns:
        df["ADAS_MMSE_ratio"] = df["ADAS13"] / (df["MMSE"] + 1)
    if "CDGLOBAL" in df.columns and "FAQ" in df.columns:
        df["CDR_FAQ_product"]   = df["CDGLOBAL"] * df["FAQ"]
        df["functional_burden"] = df["FAQ"] * (df["CDGLOBAL"] + 1)
    if "MMSE" in df.columns and "ADAS13" in df.columns:
        df["cog_composite"] = df["MMSE"] - (df["ADAS13"] / 10)
    if "RAVLT_immediate" in df.columns and "RAVLT_perc_forgetting" in df.columns:
        df["memory_efficiency"] = df["RAVLT_immediate"] * (1 - df["RAVLT_perc_forgetting"] / 100)
    if "CDGLOBAL" in df.columns and "MMSE" in df.columns:
        df["CDR_MMSE_interaction"] = df["CDGLOBAL"] * (30 - df["MMSE"])
    return df

df = add_clinical_features(df)

ENGINEERED_FEATURES = [
    "ADAS_MMSE_ratio", "CDR_FAQ_product", "functional_burden",
    "cog_composite", "memory_efficiency", "CDR_MMSE_interaction",
]
engineered_present = [c for c in ENGINEERED_FEATURES if c in df.columns]
ALL_FEATURES = available + engineered_present

print(f"\nEngineered features added: {engineered_present}")
print(f"Total features: {len(ALL_FEATURES)}")

# =========================
# LABELS
# =========================
# LABELS
# =========================
label_map = {"CN": 0, "EMCI": 1, "LMCI": 2, "AD": 3}
df["label"] = df["DX_bl"].map(label_map)

# =========================
# COMPLETE-CASE FILTER
# Remove patients with any missing NP feature value.
# Missing NP test scores are not random — TRABSCOR in particular
# may be missing because severely impaired patients could not
# complete the test. Imputing these would introduce bias.
# =========================
before = len(df)
df = df.dropna(subset=ALL_FEATURES).copy().reset_index(drop=True)
dropped = before - len(df)
print(f"\nComplete-case filter: {before} → {len(df)} patients ({dropped} dropped)")
print("Class distribution after filter:")
print(df["DX_bl"].value_counts())

X      = df[ALL_FEATURES].copy()
y      = df["label"].values
groups = df["RID"].values

sw = compute_sample_weight(class_weight="balanced", y=y)

# =========================
# PIPELINE
# No imputer — complete-case analysis applied above
# =========================
def make_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ))
    ])

gkf       = GroupKFold(n_splits=N_SPLITS)
cv_splits = list(gkf.split(X, y, groups))

# =========================
# FIGURE 1 — Class Distribution
# =========================
print("\nPlotting Figure 1: Class distribution...")

counts = df["DX_bl"].value_counts().reindex(TARGET_NAMES)

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(TARGET_NAMES, counts.values, color=COLORS, edgecolor="white", linewidth=0.8)
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
            str(count), ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("Patient Count per Diagnostic Class", fontsize=13, fontweight="bold")
ax.set_ylabel("Number of Patients")
ax.set_xlabel("Diagnosis")
ax.set_ylim(0, counts.max() * 1.15)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "np_01_class_distribution.png"), dpi=300)
plt.show()
print("  Saved: np_01_class_distribution.png")

# =========================
# FIGURE 2 — Feature Boxplots by Class
# Shows how well each feature separates the 4 classes
# =========================
print("Plotting Figure 2: Feature boxplots by class...")

# Use the most clinically interpretable base features for this plot
# Ortalama |SHAP| sıralamasına göre en önemli 8 özellik (Şekil 4.8 ile aynı sıra)
plot_features = [c for c in [
    "CDRSB", "LDELTOTAL", "cog_composite", "FAQ",
    "ADAS_MMSE_ratio", "MMSE", "TRABSCOR", "memory_efficiency"
] if c in df.columns]

feature_labels = {
    "MMSE":                  "MMSE\n(higher = better)",
    "ADAS13":                "ADAS-13\n(lower = better)",
    "CDRSB":                 "CDR Sum of Boxes\n(lower = better)",
    "FAQ":                   "FAQ\n(lower = better)",
    "RAVLT_immediate":       "RAVLT Immediate\n(higher = better)",
    "RAVLT_perc_forgetting": "RAVLT % Forgetting\n(lower = better)",
    "LDELTOTAL":             "Logical Memory Delayed\n(higher = better)",
    "TRABSCOR":              "Trail Making B (sec)\n(lower = better)",
    "cog_composite":         "Cognitive Composite*\n(higher = better)",
    "ADAS_MMSE_ratio":       "ADAS/MMSE Ratio*\n(lower = better)",
    "memory_efficiency":     "Memory Efficiency*\n(higher = better)",
}

n_cols = 4
n_rows = int(np.ceil(len(plot_features) / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
axes = axes.flatten()

palette = dict(zip(TARGET_NAMES, COLORS))

for i, col in enumerate(plot_features):
    ax = axes[i]
    plot_df = df[["DX_bl", col]].dropna()
    # Order classes clinically
    plot_df["DX_bl"] = pd.Categorical(plot_df["DX_bl"], categories=TARGET_NAMES, ordered=True)
    plot_df = plot_df.sort_values("DX_bl")

    sns.boxplot(
        data=plot_df, x="DX_bl", y=col,
        palette=palette, ax=ax,
        order=TARGET_NAMES,
        flierprops=dict(marker="o", markersize=2, alpha=0.4),
        linewidth=1.2,
    )
    ax.set_title(feature_labels.get(col, col), fontsize=10, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.spines[["top", "right"]].set_visible(False)

# Hide any unused axes
for j in range(len(plot_features), len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Neuropsychological Features by Diagnostic Class\n(* = novel composite feature proposed in this study)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "np_02_feature_boxplots.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("  Saved: np_02_feature_boxplots.png")

# =========================
# CROSS-VALIDATION
# =========================
print(f"\n=== {N_SPLITS}-FOLD CROSS-VALIDATION ===")
cv_scores = cross_val_score(
    make_pipeline(), X, y,
    cv=cv_splits,
    scoring="f1_macro",
    fit_params={"model__sample_weight": sw},
    n_jobs=-1,
)
print(f"CV Macro F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"Fold scores: {cv_scores.round(4)}")

# =========================
# OvR TASKS
# =========================
tasks = {
    "NP_cn_score":   {"positive": ["CN"],   "negative": ["EMCI", "LMCI", "AD"]},
    "NP_emci_score": {"positive": ["EMCI"], "negative": ["CN",   "LMCI", "AD"]},
    "NP_lmci_score": {"positive": ["LMCI"], "negative": ["CN",   "EMCI", "AD"]},
    "NP_ad_score":   {"positive": ["AD"],   "negative": ["CN",   "EMCI", "LMCI"]},
}

score_df = df[["RID", "DX_bl"]].copy()
score_df["VISCODE"] = "bl"

# Store per-task OvR data for ROC plot
ovr_results = {}

print("\n=== ONE-VS-REST NP MODELS ===")

for score_name, task in tasks.items():
    print(f"\n--- {score_name} ---")

    y_binary = df["DX_bl"].apply(
        lambda x: 1 if x in task["positive"] else 0
    ).values

    pos = int(y_binary.sum())
    neg = int((1 - y_binary).sum())
    print(f"  Positive ({task['positive']}): {pos}  |  Negative: {neg}")

    sw_binary = compute_sample_weight(class_weight="balanced", y=y_binary)
    pipe      = make_pipeline()

    oof_probs = cross_val_predict(
        pipe, X, y_binary,
        cv=gkf.split(X, y_binary, groups),
        method="predict_proba",
        fit_params={"model__sample_weight": sw_binary},
        n_jobs=-1,
    )[:, 1]

    y_pred    = (oof_probs >= 0.5).astype(int)
    task_auc  = roc_auc_score(y_binary, oof_probs)
    fpr, tpr, _ = roc_curve(y_binary, oof_probs)

    print(f"  OOF ROC-AUC: {task_auc:.4f}")
    print(classification_report(
        y_binary, y_pred,
        target_names=["negative", "positive"],
        digits=3, zero_division=0
    ))

    score_df[score_name] = oof_probs
    ovr_results[score_name] = {
        "fpr": fpr, "tpr": tpr, "auc": task_auc,
        "class": task["positive"][0],
    }

# =========================
# 4-CLASS EVALUATION
# =========================
print("\n=== 4-CLASS EVALUATION (OvR argmax) ===")

score_cols_ordered = ["NP_cn_score", "NP_emci_score", "NP_lmci_score", "NP_ad_score"]
pred_matrix   = score_df[score_cols_ordered].values
y_pred_4class = np.argmax(pred_matrix, axis=1)

macro_f1   = f1_score(y, y_pred_4class, average="macro")
kappa      = cohen_kappa_score(y, y_pred_4class)
bal_acc    = balanced_accuracy_score(y, y_pred_4class)

print(f"Macro F1          : {macro_f1:.4f}")
print(f"Balanced Accuracy : {bal_acc:.4f}")
print(f"Cohen Kappa       : {kappa:.4f}")
print("\nClassification Report:")
print(classification_report(y, y_pred_4class, target_names=TARGET_NAMES, digits=3))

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
    f"NP Module — Confusion Matrix (OOF)\n"
    f"Macro F1={macro_f1:.3f}  |  Kappa={kappa:.3f}",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "np_03_confusion_matrix.png"), dpi=300)
plt.show()
print("  Saved: np_03_confusion_matrix.png")

# =========================
# FIGURE 4 — Confusion Matrix (row-normalized = recall per class)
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
    "NP Module — Normalized Confusion Matrix (OOF)\n"
    "Each row sums to 1.0 (= recall per class)",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "np_04_confusion_matrix_norm.png"), dpi=300)
plt.show()
print("  Saved: np_04_confusion_matrix_norm.png")

# =========================
# FIGURE 5 — OvR ROC Curves
# =========================
print("Plotting Figure 5: ROC curves...")

fig, ax = plt.subplots(figsize=(7, 6))

for (score_name, res), color in zip(ovr_results.items(), COLORS):
    cls  = res["class"]
    label = f"{cls} vs rest  (AUC = {res['auc']:.3f})"
    ax.plot(res["fpr"], res["tpr"], lw=2, color=color, label=label)

ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random classifier")
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("NP Module — One-vs-Rest ROC Curves (OOF)", fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "np_05_roc_curves.png"), dpi=300)
plt.show()
print("  Saved: np_05_roc_curves.png")

# =========================
# FIGURE 6 — Feature Importance
# Train a final model on all data to extract importances
# =========================
print("Plotting Figure 6: Feature importance...")

final_pipe = make_pipeline()
final_pipe.fit(X, y, model__sample_weight=sw)
importances = final_pipe.named_steps["model"].feature_importances_

importance_df = pd.DataFrame({
    "Feature":    ALL_FEATURES,
    "Importance": importances,
}).sort_values("Importance", ascending=True)  # ascending for horizontal bar

# Nicer feature labels
label_map_feat = {
    "MMSE":                  "MMSE",
    "ADAS13":                "ADAS-13",
    "CDRSB":                 "CDR Sum of Boxes",
    "CDGLOBAL":              "CDR Global",
    "FAQ":                   "FAQ Total",
    "RAVLT_immediate":       "RAVLT Immediate",
    "RAVLT_learning":        "RAVLT Learning",
    "RAVLT_perc_forgetting": "RAVLT % Forgetting",
    "LDELTOTAL":             "Logical Memory Delayed",
    "TRABSCOR":              "Trail Making B",
    "ADAS_MMSE_ratio":       "ADAS/MMSE Ratio*",
    "CDR_FAQ_product":       "CDR × FAQ*",
    "functional_burden":     "Functional Burden*",
    "cog_composite":         "Cognitive Composite*",
    "memory_efficiency":     "Memory Efficiency*",
    "CDR_MMSE_interaction":  "CDR × MMSE*",
}
importance_df["Label"] = importance_df["Feature"].map(
    lambda x: label_map_feat.get(x, x)
)

fig, ax = plt.subplots(figsize=(8, 6))
colors_bar = ["#FF9800" if "*" in row["Label"] else "#2196F3"
              for _, row in importance_df.iterrows()]
bars = ax.barh(importance_df["Label"], importance_df["Importance"],
               color=colors_bar, edgecolor="white", linewidth=0.5)
ax.set_xlabel("XGBoost Feature Importance (gain)", fontsize=11)
ax.set_title("NP Module — Feature Importance\n(orange = engineered features*)",
             fontsize=12, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "np_06_feature_importance.png"), dpi=300)
plt.show()
print("  Saved: np_06_feature_importance.png")

# =========================
# FIGURE 7 — SHAP Summary Plot (beeswarm)
# FIGURE 8 — SHAP Bar Plot (mean absolute SHAP values)
#
# SHAP (SHapley Additive exPlanations) explains each prediction
# by showing how much each feature contributed to pushing the
# model toward or away from each class.
#
# We use the 4-class model trained on all data (final_pipe).
# SHAP TreeExplainer works directly with XGBoost.
# =========================
try:
    import shap
    print("\nPlotting Figure 7 & 8: SHAP explanations...")

    # Get the fitted XGBoost model and the preprocessed X
    xgb_model   = final_pipe.named_steps["model"]
    X_scaled    = final_pipe.named_steps["scaler"].transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=ALL_FEATURES)

    # Use nicer labels for plots
    X_display = X_scaled_df.rename(columns=label_map_feat)

    # TreeExplainer is fast and exact for XGBoost
    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_scaled_df)
    # Yeni SHAP sürümleri (n, özellik, sınıf) dizisi döndürür → sınıf başına listeye çevir
    if not isinstance(shap_values, list):
        shap_values = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
    # shap_values is a list of 4 arrays (one per class)
    # shape of each: (n_samples, n_features)

    # ── Figure 7: SHAP Beeswarm — one plot per class ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for i, (cls, ax) in enumerate(zip(TARGET_NAMES, axes)):
        plt.sca(ax)
        shap.summary_plot(
            shap_values[i],
            X_display,
            plot_type="dot",
            show=False,
            color_bar=True,
            max_display=12,
            plot_size=None,      # şekil boyutunu küçültmesin
        )
        ax.set_title(f"SHAP — {cls} vs Rest",
                     fontsize=12, fontweight="bold")
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))   # x sayıları üst üste binmesin
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=11)

    fig.suptitle("NP Module — SHAP Feature Contributions per Class\n"
                 "(red = feature pushes prediction toward this class, "
                 "blue = away from this class)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.set_size_inches(18, 13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "np_07_shap_beeswarm.png"),
                dpi=300, bbox_inches="tight")
    plt.show()
    print("  Saved: np_07_shap_beeswarm.png")

    # ── Figure 8: SHAP Bar — mean |SHAP| across all classes ──
    # Average absolute SHAP value across all 4 class-specific arrays
    mean_abs_shap = np.mean(
        [np.abs(shap_values[i]) for i in range(4)], axis=0
    )  # shape: (n_samples, n_features)
    mean_abs_shap_per_feature = mean_abs_shap.mean(axis=0)

    shap_bar_df = pd.DataFrame({
        "Feature":   [label_map_feat.get(f, f) for f in ALL_FEATURES],
        "MeanSHAP":  mean_abs_shap_per_feature,
    }).sort_values("MeanSHAP", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors_shap = ["#FF9800" if "*" in row["Feature"] else "#2196F3"
                   for _, row in shap_bar_df.iterrows()]
    ax.barh(shap_bar_df["Feature"], shap_bar_df["MeanSHAP"],
            color=colors_shap, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP value| (average impact on model output)",
                  fontsize=11)
    ax.set_title("NP Module — Mean Absolute SHAP Values\n"
                 "(orange = engineered features*)",
                 fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "np_08_shap_bar.png"), dpi=300)
    plt.show()
    print("  Saved: np_08_shap_bar.png")

except ImportError:
    print("\n[WARN] shap not installed — skipping SHAP figures.")
    print("       Install with: pip install shap")
except Exception as e:
    print(f"\n[WARN] SHAP figures failed: {e}")

# =========================
# SAVE SCORES
# =========================
assert (score_df["VISCODE"] == "bl").all()
assert score_df["RID"].nunique() == len(score_df), "Duplicate RIDs in output!"

score_df.to_csv(OUT_SCORES, index=False)

print(f"\n=== DONE ===")
print(f"NP scores saved : {OUT_SCORES}")
print(f"Shape           : {score_df.shape}")
print(f"\nSummary:")
print(f"  Macro F1          : {macro_f1:.4f}")
print(f"  Balanced Accuracy : {bal_acc:.4f}")
print(f"  Cohen Kappa       : {kappa:.4f}")
print(f"\nOvR ROC-AUC:")
for score_name, res in ovr_results.items():
    print(f"  {res['class']:5s}: {res['auc']:.4f}")
print(f"\nAll figures saved to: {OUT_DIR}")