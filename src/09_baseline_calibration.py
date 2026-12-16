#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_baseline_calibration.py — Three additional analyses (does NOT retrain the modules)
=================================================================================================
1) Logistic regression baseline on the 12 NP features, using the SAME outer folds as the main analysis
   (StratifiedKFold 5, seed 42, n = 1966). C is chosen in each outer training fold by inner 5-fold CV
   (nested). Paired bootstrap comparison with the fusion model and the NP module.
2) Calibration: multiclass Brier score for fusion (main model, nested_cv_noflags) and LR,
   per-class calibration curves (figure).
3) 95% bootstrap CIs for the main metrics (fusion, NP module, LR): macro F1, kappa, balanced accuracy, macro AUC.

Reads : ADNIMERGE + fusion/nested_cv_noflags/nested_predictions.csv
Writes: fusion/baseline_calibration/ (CSV + PNG).
Run time: ~1–3 min.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (f1_score, cohen_kappa_score, balanced_accuracy_score,
                             roc_auc_score)

# =========================
# PATHS
# =========================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

ADNI_PATH = os.path.join(DATA_DIR, "ADNIMERGE_11Nov2025.csv")
FUS_DIR   = os.path.join(RESULTS_DIR, "fusion")
PRED_PATH = os.path.join(FUS_DIR, "nested_cv_noflags", "nested_predictions.csv")
OUT_DIR   = os.path.join(FUS_DIR, "baseline_calibration")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_BOOT = 2000
NAMES = ["CN", "EMCI", "LMCI", "AD"]
LABEL_MAP = {n: i for i, n in enumerate(NAMES)}

# =========================
# NP COHORT (identical to 05_nested_cv_fusion.py)
# =========================
adni = pd.read_csv(ADNI_PATH, low_memory=False)
base = adni[(adni["VISCODE"].astype(str) == "bl") &
            (adni["DX_bl"].isin(NAMES))].copy().reset_index(drop=True)
NP_BASE = ["MMSE", "ADAS13", "CDRSB", "FAQ", "RAVLT_immediate", "RAVLT_learning",
           "RAVLT_perc_forgetting", "LDELTOTAL", "TRABSCOR"]
np_df = base.copy()
np_df["ADAS_MMSE_ratio"]   = np_df["ADAS13"] / (np_df["MMSE"] + 1)
np_df["cog_composite"]     = np_df["MMSE"] - (np_df["ADAS13"] / 10)
np_df["memory_efficiency"] = np_df["RAVLT_immediate"] * (1 - np_df["RAVLT_perc_forgetting"] / 100)
NP_FEATS = NP_BASE + ["ADAS_MMSE_ratio", "cog_composite", "memory_efficiency"]
np_df = np_df.dropna(subset=NP_FEATS).copy().reset_index(drop=True)
np_df["label"] = np_df["DX_bl"].map(LABEL_MAP)
print(f"NP kohortu: {len(np_df)} (beklenen 1966)")

X, y, rids = np_df[NP_FEATS].values, np_df["label"].values, np_df["RID"].values

# =========================
# 1) LOGISTIC REGRESSION BASELINE (nested CV, same outer folds)
# =========================
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
lr_proba = np.zeros((len(y), 4)); lr_fold = np.zeros(len(y), int); chosen_C = []
for k, (tr, te) in enumerate(outer.split(rids, y), start=1):
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(max_iter=5000, class_weight="balanced",
                                                  random_state=RANDOM_STATE))])
    gs = GridSearchCV(pipe, {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]},
                      cv=inner, scoring="f1_macro", n_jobs=-1)
    gs.fit(X[tr], y[tr])
    lr_proba[te] = gs.predict_proba(X[te]); lr_fold[te] = k
    chosen_C.append(gs.best_params_["model__C"])
print(f"LR: C selected in each outer fold = {chosen_C}")
LR = pd.DataFrame(lr_proba, columns=[f"lr_{c}" for c in NAMES]); LR["RID"] = rids; LR["label_lr"] = y
LR["lr_fold"] = lr_fold
LR.to_csv(os.path.join(OUT_DIR, "lr_baseline_predictions.csv"), index=False)

# =========================
# MERGE WITH MAIN-MODEL PREDICTIONS
# =========================
P = pd.read_csv(PRED_PATH).merge(LR, on="RID", how="inner")
assert len(P) == len(np_df), "RID match incomplete"
assert (P["label"] == P["label_lr"]).all(), "Label mismatch"
assert (P["fold"] == P["lr_fold"]).all(), "Outer folds differ from the main analysis"
print("Check passed: same 1966 participants, same labels, same outer folds.")

yt = P["label"].values
fus_p = P[[f"p_{c}" for c in NAMES]].values
np_s  = P[[f"NP_{c}_score" for c in ["cn", "emci", "lmci", "ad"]]].values
np_p  = np_s / np_s.sum(axis=1, keepdims=True)      # normalise OvR scores (for Brier only)
lr_p  = P[[f"lr_{c}" for c in NAMES]].values
models = {"Fusion": (P["fusion_pred"].values, fus_p),
          "NP module": (P["np_pred"].values, np_p),
          "Logistic Regression (NP features)": (lr_p.argmax(1), lr_p)}

def brier(Y, prob):
    onehot = np.eye(4)[Y]
    return np.mean(np.sum((prob - onehot) ** 2, axis=1))

def macro_auc(Y, prob, ovr_mean=False):
    if ovr_mean:   # NP module: mean of per-class OvR AUCs, as in the paper (unnormalised scores)
        return np.mean([roc_auc_score((Y == c).astype(int), prob[:, c]) for c in range(4)])
    return roc_auc_score(Y, prob, multi_class="ovr", average="macro")

def all_metrics(name, Y, pred, prob):
    return {"macro_f1": f1_score(Y, pred, average="macro"),
            "kappa": cohen_kappa_score(Y, pred),
            "balanced_acc": balanced_accuracy_score(Y, pred),
            "macro_auc": macro_auc(Y, np_s if name == "NP module" else prob, ovr_mean=(name == "NP module")),
            "brier": brier(Y, prob)}

# =========================
# 3) BOOTSTRAP CIs + PAIRED DIFFERENCES
# =========================
rng = np.random.default_rng(RANDOM_STATE)
idx = rng.integers(0, len(yt), (N_BOOT, len(yt)))
point, boots = {}, {}
for name, (pred, prob) in models.items():
    point[name] = all_metrics(name, yt, pred, prob)
    boots[name] = pd.DataFrame([all_metrics(name, yt[i], pred[i], prob[i]) for i in idx])

rows = []
for name in models:
    r = {"model": name}
    for m, v in point[name].items():
        lo, hi = np.percentile(boots[name][m], [2.5, 97.5])
        r[m] = v; r[f"{m}_lo"] = lo; r[f"{m}_hi"] = hi
    rows.append(r)
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT_DIR, "metrics_CI.csv"), index=False)

cmp = []
for a, b in [("Fusion", "Logistic Regression (NP features)"),
             ("NP module", "Logistic Regression (NP features)")]:
    for m in ["macro_f1", "kappa", "macro_auc", "brier"]:
        d = boots[a][m].values - boots[b][m].values
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / N_BOOT)
        cmp.append({"comparison": f"{a} − {b}", "metric": m,
                    "diff": point[a][m] - point[b][m], "lo": lo, "hi": hi, "p": p})
C = pd.DataFrame(cmp); C.to_csv(os.path.join(OUT_DIR, "comparisons.csv"), index=False)

# =========================
# 2) CALIBRATION CURVES (fusion and LR)
# =========================
fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
for c, ax in enumerate(axes):
    yc = (yt == c).astype(int)
    for name, prob, mk in [("Fusion", fus_p, "o-"), ("Logistic Regression", lr_p, "s--")]:
        fr, mp = calibration_curve(yc, prob[:, c], n_bins=10, strategy="quantile")
        ax.plot(mp, fr, mk, ms=4, lw=1.4, label=name)
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
    ax.set_title(f"{NAMES[c]} vs rest"); ax.set_xlabel("Mean predicted probability")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axes[0].set_ylabel("Observed fraction"); axes[0].legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "calibration_curves.png"), dpi=300, bbox_inches="tight")
plt.show()

# =========================
# OUTPUT
# =========================
pd.set_option("display.width", 200)
print("\n" + "=" * 80 + f"\nMETRICS (95% bootstrap CI, n = {len(yt)})\n" + "=" * 80)
for _, r in S.iterrows():
    print(f"\n{r['model']}")
    for m in ["macro_f1", "kappa", "balanced_acc", "macro_auc", "brier"]:
        print(f"  {m:13s} {r[m]:.3f}  [{r[m+'_lo']:.3f}, {r[m+'_hi']:.3f}]")
print("\nNote: the NP module Brier score is computed from normalised OvR scores (approximate).")
print("\n" + "=" * 80 + "\nPAIRED DIFFERENCES\n" + "=" * 80)
for _, r in C.iterrows():
    print(f"  {r['comparison']:50s} {r['metric']:10s} {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  p={r['p']:.3f}")
print(f"\nSaved: {OUT_DIR}")
