#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_complete_case_analysis.py — Leakage-free (nested CV) binary tasks and modality-contribution tests
==============================================================================================
To avoid data leakage, ALL steps are done inside the outer training fold:
  - module training and module hyperparameter search (40 iterations; NP fixed)
  - OOF scores used to train the fusion model (5-fold GroupKFold within the outer training set)
  - KNN imputation of BIO/PET scores (after standardisation) and scaling
  - availability indicators are NOT used
The outer split is the SAME as in 05_nested_cv_fusion.py (StratifiedKFold 5, seed 42, n = 1966),
so the module hyperparameters match the main nested analysis.

Modules are trained ONCE per outer fold; the same (leakage-free) scores are used for all tasks:
  Tasks    : four-class, CN–MCI (EMCI+LMCI), MCI–AD, EMCI–LMCI, CN–AD
  NP version: full NP (12 features) and reduced NP without diagnosis-defining tests (7 features)
  Groups   : NP, NP+MRI, NP+BIO, NP+PET, NP+MRI+PET, all modalities
  Classifier: ExtraTrees (500 trees, max_features="sqrt", balanced class weights) —
              the SAME for all groups, so differences come only from the added modality
COMPLETE-CASE analysis: each group is compared, in participants who actually have that group's data,
with an NP-only model trained on the same participants (no imputation, no missingness shortcut).
Statistics: for each group vs. the "NP only" group of the same task, on the outer-test predictions,
paired bootstrap (2000) differences in macro F1 and AUC, 95% CI and two-sided p;
Holm correction for the 5 comparisons within each task × NP version.

Outputs (OUT_DIR): results.csv, comparisons.csv, predictions.csv, module_scores.csv,
                   complete_case_comparisons.csv (figure: 12_summary_figure.py)
Run time: ~35–45 min (mostly module hyperparameter searches).
"""
import os
import time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import (GroupKFold, StratifiedKFold,
                                     RandomizedSearchCV, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (f1_score, balanced_accuracy_score, cohen_kappa_score,
                             recall_score, roc_auc_score, confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight
from xgboost import XGBClassifier

# =========================
# PATHS & SETTINGS
# =========================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

ADNI_PATH   = os.path.join(DATA_DIR, "ADNIMERGE_11Nov2025.csv")
PLASMA_PATH = os.path.join(DATA_DIR, "UPENN_PLASMA_FUJIREBIO_QUANTERIX_08Jan2026.csv")
PET_PATH    = os.path.join(DATA_DIR, "UCBERKELEY_AMY_6MM_17Apr2026.csv")
NP_SCORES   = os.path.join(SCORES_DIR, "neuropsych_scores.csv")   # read-only, for a sanity check
OUT_DIR     = os.path.join(RESULTS_DIR, "fusion", "complete_case_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_OUTER      = 5
N_INNER      = 5
N_ITER_MOD   = 40   # module hyperparameter search (as in module scripts)
N_ITER_ET    = 30   # fusion ET hyperparameter search (as in fusion script)
N_BOOT       = 2000
TARGET_NAMES = ["CN", "EMCI", "LMCI", "AD"]
LABEL_MAP    = {n: i for i, n in enumerate(TARGET_NAMES)}

T0 = time.time()
def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)

# =========================
# MODULE DATA (identical preprocessing to the module scripts)
# =========================
log("Loading ADNIMERGE...")
adni = pd.read_csv(ADNI_PATH, low_memory=False)
base = adni[(adni["VISCODE"].astype(str) == "bl") &
            (adni["DX_bl"].isin(TARGET_NAMES))].copy().reset_index(drop=True)
assert base["RID"].nunique() == len(base)
log(f"Baseline 4-class cohort: {len(base)}")

# ---- NP ----
NP_BASE = ["MMSE", "ADAS13", "CDRSB", "FAQ", "RAVLT_immediate", "RAVLT_learning",
           "RAVLT_perc_forgetting", "LDELTOTAL", "TRABSCOR"]
np_df = base.copy()
np_df["ADAS_MMSE_ratio"]   = np_df["ADAS13"] / (np_df["MMSE"] + 1)
np_df["cog_composite"]     = np_df["MMSE"] - (np_df["ADAS13"] / 10)
np_df["memory_efficiency"] = np_df["RAVLT_immediate"] * (1 - np_df["RAVLT_perc_forgetting"] / 100)
NP_FEATS = NP_BASE + ["ADAS_MMSE_ratio", "cog_composite", "memory_efficiency"]
np_df = np_df.dropna(subset=NP_FEATS).copy().reset_index(drop=True)   # cohort: 12 features → 1966
# reduced NP: remove tests used in the ADNI diagnostic criteria and MMSE-based derivatives
NPR_FEATS = [f for f in NP_FEATS
             if f not in ["MMSE", "CDRSB", "LDELTOTAL", "ADAS_MMSE_ratio", "cog_composite"]]

# ---- MRI ----
mri_df = base.copy()
MRI_RAW = ["Hippocampus", "Ventricles", "WholeBrain", "Entorhinal", "MidTemp", "Fusiform", "ICV"]
mri_df["mri_available"] = mri_df["Hippocampus"].notna().astype(int)
icv_map = {"Hippocampus": "hipp_icv_ratio", "Ventricles": "vent_icv_ratio",
           "WholeBrain": "brain_icv_ratio", "Entorhinal": "entor_icv_ratio",
           "MidTemp": "midtemp_icv_ratio", "Fusiform": "fusiform_icv_ratio"}
for c, r in icv_map.items():
    mri_df[r] = mri_df[c] / (mri_df["ICV"] + 1e-5)
mri_df["hipp_brain_ratio"]    = mri_df["Hippocampus"] / (mri_df["WholeBrain"] + 1e-5)
mri_df["vent_brain_ratio"]    = mri_df["Ventricles"] / (mri_df["WholeBrain"] + 1e-5)
mri_df["entor_hipp_ratio"]    = mri_df["Entorhinal"] / (mri_df["Hippocampus"] + 1e-5)
mri_df["medial_temporal_icv"] = (mri_df["Hippocampus"] + mri_df["Entorhinal"]) / (mri_df["ICV"] + 1e-5)
MRI_FEATS = (MRI_RAW + list(icv_map.values()) +
             ["hipp_brain_ratio", "vent_brain_ratio", "entor_hipp_ratio",
              "medial_temporal_icv", "mri_available"])
mri_df = mri_df[mri_df["mri_available"] == 1].copy().reset_index(drop=True)

# ---- BIO ----
log("Loading plasma data...")
plasma = pd.read_csv(PLASMA_PATH, low_memory=False)
if "PTID" in plasma.columns:
    plasma = plasma[~plasma["PTID"].astype(str).str.startswith("381_S_")].copy()
plasma = plasma[plasma["VISCODE"].astype(str) == "bl"].copy()
plasma = plasma.drop_duplicates(subset=["RID"], keep="first").copy()
PLASMA = ["pT217_F", "AB42_F", "AB42_AB40_F", "pT217_AB42_F", "NfL_Q", "GFAP_Q"]
bio_df = plasma.merge(base[["RID", "DX_bl"]], on="RID", how="inner")
for c in PLASMA:
    bad = (bio_df[c] <= 0) | (~np.isfinite(bio_df[c]))
    bio_df.loc[bad, c] = np.nan
bio_df = bio_df.dropna(subset=PLASMA).copy()
bio_df = bio_df.drop_duplicates(subset=["RID"]).reset_index(drop=True)
log_feats = []
for src, dst in {"pT217_F": "log_pT217", "NfL_Q": "log_NfL", "GFAP_Q": "log_GFAP",
                 "AB42_F": "log_AB42", "AB40_F": "log_AB40"}.items():
    if src in bio_df.columns:
        v = bio_df[src].copy()
        v[v <= 0] = np.nan
        bio_df[dst] = np.log1p(v)
        log_feats.append(dst)
bio_df["pT217_NfL_ratio"] = bio_df["pT217_F"] / (bio_df["NfL_Q"] + 1e-8)
bio_df["GFAP_NfL_ratio"]  = bio_df["GFAP_Q"] / (bio_df["NfL_Q"] + 1e-8)
bio_df["bio_available"]   = 1
BIO_FEATS = PLASMA + log_feats + ["pT217_NfL_ratio", "GFAP_NfL_ratio", "bio_available"]

# ---- PET ----
log("Loading PET data...")
pet = pd.read_csv(PET_PATH, low_memory=False)
pet = pet[pet["VISCODE2"].astype(str) == "bl"].copy()
pet = pet.drop_duplicates(subset=["RID"], keep="first").copy()
pet = pet[pet["qc_flag"] == 2].copy()
pet_df = pet.merge(base[["RID", "DX_bl"]], on="RID", how="inner")
pet_df["TRACER_FBP"] = (pet_df["TRACER"].astype(str) == "FBP").astype(int)
pet_df["AMYLOID_STATUS"] = pd.to_numeric(pet_df["AMYLOID_STATUS"], errors="coerce").fillna(0).astype(int)
pet_df["suvr_centiloid_ratio"] = pet_df["SUMMARY_SUVR"] / (pet_df["CENTILOIDS"].abs() + 1e-5)
pet_df["pet_available"] = 1
pet_df = pet_df.dropna(subset=["SUMMARY_SUVR", "CENTILOIDS", "COMPOSITE_REF_SUVR"]).reset_index(drop=True)
PET_FEATS = ["SUMMARY_SUVR", "CENTILOIDS", "COMPOSITE_REF_SUVR", "TRACER_FBP",
             "AMYLOID_STATUS", "suvr_centiloid_ratio", "pet_available"]

# =========================
# MODULE SPECIFICATIONS
# =========================
NP_FIXED = dict(n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8)
MRI_GRID = {"model__n_estimators": [200, 300, 400, 500], "model__max_depth": [3, 4, 5, 6],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1], "model__subsample": [0.7, 0.8, 0.9],
            "model__colsample_bytree": [0.7, 0.8, 0.9], "model__min_child_weight": [1, 3, 5],
            "model__gamma": [0, 0.1, 0.2], "model__reg_alpha": [0, 0.1, 0.5],
            "model__reg_lambda": [1, 2, 5]}
BIO_GRID = {"model__n_estimators": [100, 200, 300, 400], "model__max_depth": [2, 3, 4, 5],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1], "model__subsample": [0.7, 0.8, 0.9],
            "model__colsample_bytree": [0.7, 0.8, 0.9], "model__min_child_weight": [3, 5, 10, 15],
            "model__gamma": [0, 0.1, 0.2, 0.5], "model__reg_alpha": [0, 0.1, 0.5, 1.0],
            "model__reg_lambda": [1, 2, 5, 10]}
PET_GRID = dict(MRI_GRID, **{"model__min_child_weight": [1, 3, 5, 10]})

MODULES = {
    "NP":  dict(df=np_df,  feats=NP_FEATS,  imputer=False, grid=None,     fixed=NP_FIXED),
    "NPR": dict(df=np_df,  feats=NPR_FEATS, imputer=False, grid=None,     fixed=NP_FIXED),
    "MRI": dict(df=mri_df, feats=MRI_FEATS, imputer=True,  grid=MRI_GRID, fixed=None),
    "BIO": dict(df=bio_df, feats=BIO_FEATS, imputer=True,  grid=BIO_GRID, fixed=None),
    "PET": dict(df=pet_df, feats=PET_FEATS, imputer=True,  grid=PET_GRID, fixed=None),
}
for m, s in MODULES.items():
    s["df"]["label"] = s["df"]["DX_bl"].map(LABEL_MAP)
    log(f"{m} module cohort: {len(s['df'])} participants, {len(s['feats'])} features")
# Expected: NP 1966, MRI 1760, BIO 403, PET 1053

def module_pipe(params, imputer):
    steps = [("imputer", SimpleImputer(strategy="median"))] if imputer else []
    steps += [("scaler", StandardScaler()),
              ("model", XGBClassifier(eval_metric="mlogloss", random_state=RANDOM_STATE,
                                      n_jobs=-1, **params))]
    return Pipeline(steps)

def tune_module(spec, X, y, groups):
    if spec["grid"] is None:
        return dict(spec["fixed"])
    splits = list(GroupKFold(n_splits=N_INNER).split(X, y, groups))
    search = RandomizedSearchCV(module_pipe({}, spec["imputer"]), spec["grid"],
                                n_iter=N_ITER_MOD, cv=splits, scoring="f1_macro",
                                random_state=RANDOM_STATE, n_jobs=-1, refit=False)
    search.fit(X, y)
    return {k.replace("model__", ""): v for k, v in search.best_params_.items()}

def ovr_oof(params, imputer, X, y, groups):
    out = np.zeros((len(X), 4))
    splits = list(GroupKFold(n_splits=N_INNER).split(X, y, groups))
    for c in range(4):
        yb = (y == c).astype(int)
        for tr, te in splits:
            m = module_pipe(params, imputer)
            m.fit(X[tr], yb[tr], model__sample_weight=compute_sample_weight("balanced", yb[tr]))
            out[te, c] = m.predict_proba(X[te])[:, 1]
    return out

def ovr_fit_predict(params, imputer, Xtr, ytr, Xte):
    out = np.zeros((len(Xte), 4))
    for c in range(4):
        yb = (ytr == c).astype(int)
        m = module_pipe(params, imputer)
        m.fit(Xtr, yb, model__sample_weight=compute_sample_weight("balanced", yb))
        out[:, c] = m.predict_proba(Xte)[:, 1]
    return out
# =========================
# FUSION COMPONENTS
# =========================
def cols(p):
    return [f"{p}_{c}_score" for c in ["cn", "emci", "lmci", "ad"]]

class BlockKNNImputer(BaseEstimator, TransformerMixin):
    """Imputes the BIO/PET score blocks by KNN in the standardised NP score space.
    The scaler and KNN are learned only on the fit() data (outer training set)."""
    def __init__(self, np_idx=(), blocks=(), n_neighbors=10):
        self.np_idx = np_idx
        self.blocks = blocks
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.models_ = []
        for b in (self.blocks if len(self.np_idx) else ()):
            c = list(self.np_idx) + list(b)
            sc = StandardScaler().fit(X[:, c])
            knn = KNNImputer(n_neighbors=self.n_neighbors).fit(sc.transform(X[:, c]))
            self.models_.append((c, sc, knn))
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        for c, sc, knn in self.models_:
            X[:, c] = sc.inverse_transform(knn.transform(sc.transform(X[:, c])))
        return X

def fusion_model(feat_cols, y_train):
    idx = lambda p: tuple(i for i, c in enumerate(feat_cols) if c.startswith(p + "_"))
    np_idx = idx("NP") or idx("NPR")
    blocks = tuple(b for b in (idx("BIO"), idx("PET")) if b)
    classes = np.unique(y_train)
    wd = dict(zip(classes, compute_class_weight("balanced", classes=classes, y=y_train)))
    return Pipeline([("knn", BlockKNNImputer(np_idx=np_idx, blocks=blocks)),
                     ("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("model", ExtraTreesClassifier(n_estimators=500, max_features="sqrt",
                                                    class_weight=wd, random_state=RANDOM_STATE,
                                                    n_jobs=-1))])

TASKS = {   # name: (negative classes, positive classes); None = four-class
    "4-class":      None,
    "CN vs MCI":    (["CN"], ["EMCI", "LMCI"]),
    "MCI vs AD":    (["EMCI", "LMCI"], ["AD"]),
    "EMCI vs LMCI": (["EMCI"], ["LMCI"]),
    "CN vs AD":     (["CN"], ["AD"]),
}
def groups_for(npk):
    return {"NP": cols(npk),
            "NP+MRI": cols(npk) + cols("MRI"),
            "NP+BIO": cols(npk) + cols("BIO"),
            "NP+PET": cols(npk) + cols("PET"),
            "NP+MRI+PET": cols(npk) + cols("MRI") + cols("PET"),
            "All": cols(npk) + cols("MRI") + cols("BIO") + cols("PET")}
NP_VERSIONS = {"full": "NP", "reduced": "NPR"}

def task_labels(task, lab4):
    """Task label from the four-class label; -1 for participants not in the task."""
    if TASKS[task] is None:
        return lab4.copy()
    neg, pos = TASKS[task]
    out = np.full(len(lab4), -1)
    out[np.isin(lab4, [LABEL_MAP[c] for c in neg])] = 0
    out[np.isin(lab4, [LABEL_MAP[c] for c in pos])] = 1
    return out

# =========================
# NESTED CV
# =========================
SCORE_COLS = sum((cols(m) for m in ["NP", "NPR", "MRI", "BIO", "PET"]), [])
fus   = np_df[["RID", "DX_bl", "label"]].reset_index(drop=True)
y_all = fus["label"].values
rids  = fus["RID"].values
outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=RANDOM_STATE)

pred_rows, modscore_rows, cc_rows = [], [], []
for k, (tr_i, te_i) in enumerate(outer.split(rids, y_all), start=1):
    log(f"===== OUTER FOLD {k}/{N_OUTER}: train={len(tr_i)}, test={len(te_i)} =====")
    test_rids = set(rids[te_i])
    F_tr = pd.DataFrame(np.nan, index=rids[tr_i], columns=SCORE_COLS)
    F_te = pd.DataFrame(np.nan, index=rids[te_i], columns=SCORE_COLS)

    for m, s in MODULES.items():
        d = s["df"]
        d_tr = d[~d["RID"].isin(test_rids)].reset_index(drop=True)
        d_te = d[d["RID"].isin(test_rids)].reset_index(drop=True)
        assert not (set(d_tr["RID"]) & test_rids), "Leakage: test participant in training data"
        Xtr, ytr, gtr = d_tr[s["feats"]].values, d_tr["label"].values, d_tr["RID"].values
        params = tune_module(s, Xtr, ytr, gtr)
        oof = ovr_oof(params, s["imputer"], Xtr, ytr, gtr)
        keep = np.isin(d_tr["RID"].values, F_tr.index)
        F_tr.loc[d_tr["RID"].values[keep], cols(m)] = oof[keep]
        if len(d_te):
            F_te.loc[d_te["RID"].values, cols(m)] = ovr_fit_predict(
                params, s["imputer"], Xtr, ytr, d_te[s["feats"]].values)
        log(f"  {m}: train={len(d_tr)}, test={len(d_te)}")

    os.makedirs(os.path.join(OUT_DIR, "fold_scores"), exist_ok=True)   # saved so the modules need not be retrained later
    F_tr.assign(label=y_all[tr_i]).to_csv(os.path.join(OUT_DIR, "fold_scores", f"F_train_fold{k}.csv"), index_label="RID")
    F_te.assign(label=y_all[te_i]).to_csv(os.path.join(OUT_DIR, "fold_scores", f"F_test_fold{k}.csv"), index_label="RID")
    ms = F_te.copy(); ms["RID"] = ms.index; ms["label"] = y_all[te_i]; ms["fold"] = k
    modscore_rows.append(ms.reset_index(drop=True))

    lab_tr, lab_te = y_all[tr_i], y_all[te_i]
    for task in TASKS:
        yt_tr, yt_te = task_labels(task, lab_tr), task_labels(task, lab_te)
        mtr, mte = yt_tr >= 0, yt_te >= 0
        for ver, npk in NP_VERSIONS.items():
            for g, gc in groups_for(npk).items():
                model = fusion_model(gc, yt_tr[mtr])
                model.fit(F_tr[gc].values[mtr], yt_tr[mtr])
                proba = model.predict_proba(F_te[gc].values[mte])
                r = pd.DataFrame({"RID": rids[te_i][mte], "fold": k, "task": task,
                                  "np_version": ver, "group": g, "y": yt_te[mte],
                                  "pred": proba.argmax(axis=1)})
                for j in range(proba.shape[1]):
                    r[f"p{j}"] = proba[:, j]
                pred_rows.append(r)
        # COMPLETE CASE: each group, in participants with REAL data for its modalities,
        # is compared with an "NP only" model trained on the same participants (no imputation)
        for ver, npk in NP_VERSIONS.items():
            for g, gc in groups_for(npk).items():
                if g == "NP":
                    continue
                mods = [m for m in ["MRI", "BIO", "PET"] if cols(m)[0] in gc]
                real_tr = F_tr[[cols(m)[0] for m in mods]].notna().all(axis=1).values
                real_te = F_te[[cols(m)[0] for m in mods]].notna().all(axis=1).values
                a_tr, a_te = mtr & real_tr, mte & real_te
                if a_te.sum() == 0 or len(np.unique(yt_tr[a_tr])) < 2:
                    continue
                for which, fc in [("NP", cols(npk)), ("group", gc)]:
                    model = fusion_model(fc, yt_tr[a_tr])
                    model.fit(F_tr[fc].values[a_tr], yt_tr[a_tr])
                    proba = model.predict_proba(F_te[fc].values[a_te])
                    if proba.shape[1] < (2 if TASKS[task] else 4):      # if a class is missing in training
                        full = np.zeros((len(proba), 2 if TASKS[task] else 4))
                        full[:, model.classes_] = proba; proba = full
                    r = pd.DataFrame({"RID": rids[te_i][a_te], "fold": k, "task": task,
                                      "np_version": ver, "group": g, "which": which,
                                      "y": yt_te[a_te], "pred": proba.argmax(axis=1)})
                    for j in range(proba.shape[1]):
                        r[f"p{j}"] = proba[:, j]
                    cc_rows.append(r)
        log(f"  {task}: train={int(mtr.sum())}, test={int(mte.sum())} — imputed and complete-case fusion models trained")

P = pd.concat(pred_rows, ignore_index=True)
CC = pd.concat(cc_rows, ignore_index=True)
CC.to_csv(os.path.join(OUT_DIR, "complete_case_predictions.csv"), index=False)
P.to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)
pd.concat(modscore_rows, ignore_index=True).to_csv(os.path.join(OUT_DIR, "module_scores.csv"), index=False)

# =========================
# METRICS AND STATISTICS
# =========================
def metrics(y, pred, prob):
    out = {"n": len(y), "macro_f1": f1_score(y, pred, average="macro"),
           "balanced_acc": balanced_accuracy_score(y, pred)}
    if prob.shape[1] == 2:
        out["auc"] = roc_auc_score(y, prob[:, 1])
        cm = confusion_matrix(y, pred, labels=[0, 1])
        out["sensitivity"] = cm[1, 1] / cm[1].sum()
        out["specificity"] = cm[0, 0] / cm[0].sum()
    else:
        out["auc"] = roc_auc_score(y, prob, multi_class="ovr", average="macro")
        out["kappa"] = cohen_kappa_score(y, pred)
        for i, c in enumerate(TARGET_NAMES):
            out[f"sens_{c}"] = recall_score(y, pred, labels=[i], average=None)[0]
    return out

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
    return adj

rng = np.random.default_rng(RANDOM_STATE)
res_rows, cmp_rows = [], []
for task in TASKS:
    for ver in NP_VERSIONS:
        sub = P[(P["task"] == task) & (P["np_version"] == ver)]
        pc = [c for c in sub.columns if c.startswith("p") and c[1:].isdigit() and sub[c].notna().any()]
        G = {g: d.sort_values("RID") for g, d in sub.groupby("group")}
        base = G["NP"]; y = base["y"].values
        idx = rng.integers(0, len(y), (N_BOOT, len(y)))          # same bootstrap samples for all groups
        def boot(d, fn):
            yp, pr = d["pred"].values, d[pc].values
            return np.array([fn(y[i], yp[i], pr[i]) for i in idx])
        f1fn  = lambda yy, pp, pr: f1_score(yy, pp, average="macro")
        aucfn = (lambda yy, pp, pr: roc_auc_score(yy, pr[:, 1])) if len(pc) == 2 else \
                (lambda yy, pp, pr: roc_auc_score(yy, pr, multi_class="ovr", average="macro"))
        bF, bA = boot(base, f1fn), boot(base, aucfn)
        for g in ["NP", "NP+MRI", "NP+BIO", "NP+PET", "NP+MRI+PET", "All"]:
            d = G[g]; assert (d["RID"].values == base["RID"].values).all()
            res_rows.append({"task": task, "np_version": ver, "group": g,
                             **metrics(y, d["pred"].values, d[pc].values)})
        crow = []
        for g in ["NP+MRI", "NP+BIO", "NP+PET", "NP+MRI+PET", "All"]:
            dF, dA = boot(G[g], f1fn) - bF, boot(G[g], aucfn) - bA
            row = {"task": task, "np_version": ver, "group": g}
            for nm, dd in [("f1", dF), ("auc", dA)]:
                row[f"d_{nm}"] = dd.mean()
                row[f"d_{nm}_lo"], row[f"d_{nm}_hi"] = np.percentile(dd, [2.5, 97.5])
                row[f"p_{nm}"] = max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / N_BOOT)
            crow.append(row)
        for nm in ["f1", "auc"]:
            adj = holm([r[f"p_{nm}"] for r in crow])
            for r, a in zip(crow, adj):
                r[f"p_{nm}_holm"] = a
        cmp_rows += crow

R, C = pd.DataFrame(res_rows), pd.DataFrame(cmp_rows)
R.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False)
C.to_csv(os.path.join(OUT_DIR, "comparisons.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for ver, title in [("full", "FULL NP (12 features)"), ("reduced", "REDUCED NP (7 features)")]:
    print("\n" + "=" * 90 + f"\n{title} — nested CV, outer-test predictions\n" + "=" * 90)
    for task in TASKS:
        r = R[(R["task"] == task) & (R["np_version"] == ver)].set_index("group")
        c = C[(C["task"] == task) & (C["np_version"] == ver)].set_index("group")
        extra = "sensitivity" if task != "4-class" else "kappa"
        print(f"\n--- {task} (n={int(r['n'].iloc[0])}) ---")
        print(f"{'Group':12s} {'MacroF1':>8s} {'AUC':>7s} {'BalAcc':>8s} {extra[:8]:>8s}   "
              f"{'ΔF1 [95% CI]':>26s} {'p_Holm':>7s}   {'ΔAUC [95% CI]':>26s} {'p_Holm':>7s}")
        for g in r.index:
            line = (f"{g:12s} {r.loc[g,'macro_f1']:8.4f} {r.loc[g,'auc']:7.4f} "
                    f"{r.loc[g,'balanced_acc']:8.4f} {r.loc[g,extra]:8.4f}   ")
            if g in c.index:
                q = c.loc[g]
                line += (f"{q['d_f1']:+.4f} [{q['d_f1_lo']:+.4f}, {q['d_f1_hi']:+.4f}] {q['p_f1_holm']:7.3f}   "
                         f"{q['d_auc']:+.4f} [{q['d_auc_lo']:+.4f}, {q['d_auc_hi']:+.4f}] {q['p_auc_holm']:7.3f}")
            else:
                line += "(reference)"
            print(line)
        if task != "4-class":
            print(f"  Specificity: " + "  ".join(f"{g}={r.loc[g,'specificity']:.3f}" for g in r.index))
        else:
            print("  Sensitivity (CN/EMCI/LMCI/AD): " + "  ".join(
                f"{g}=" + "/".join(f"{r.loc[g, 'sens_'+c]:.3f}" for c in TARGET_NAMES) for g in ["NP", "All"]))

# =========================
# COMPLETE-CASE COMPARISONS (no imputation)
# =========================
cc_out = []
for task in TASKS:
    for ver in NP_VERSIONS:
        rows = []
        for g in ["NP+MRI", "NP+BIO", "NP+PET", "NP+MRI+PET", "All"]:
            sub = CC[(CC.task == task) & (CC.np_version == ver) & (CC.group == g)]
            if sub.empty:
                continue
            a = sub[sub.which == "NP"].sort_values("RID"); b = sub[sub.which == "group"].sort_values("RID")
            assert (a["RID"].values == b["RID"].values).all()
            pc = [c for c in a.columns if c.startswith("p") and c[1:].isdigit() and a[c].notna().any()]
            y = a["y"].values
            if len(np.unique(y)) < len(pc):
                continue
            aucfn = (lambda yy, pr: roc_auc_score(yy, pr[:, 1])) if len(pc) == 2 else \
                    (lambda yy, pr: roc_auc_score(yy, pr, multi_class="ovr", average="macro"))
            idx = rng.integers(0, len(y), (N_BOOT, len(y)))
            ok = np.array([len(np.unique(y[i])) == len(pc) for i in idx]); idx = idx[ok]
            pa, pb, Pa, Pb = a["pred"].values, b["pred"].values, a[pc].values, b[pc].values
            dF = np.array([f1_score(y[i], pb[i], average="macro") - f1_score(y[i], pa[i], average="macro") for i in idx])
            dA = np.array([aucfn(y[i], Pb[i]) - aucfn(y[i], Pa[i]) for i in idx])
            row = {"task": task, "np_version": ver, "group": g, "n": len(y),
                   "f1_NP": f1_score(y, pa, average="macro"), "f1_group": f1_score(y, pb, average="macro"),
                   "auc_NP": aucfn(y, Pa), "auc_group": aucfn(y, Pb)}
            for nm, dd in [("f1", dF), ("auc", dA)]:
                row[f"d_{nm}"] = row[f"{nm}_group"] - row[f"{nm}_NP"]
                row[f"d_{nm}_lo"], row[f"d_{nm}_hi"] = np.percentile(dd, [2.5, 97.5])
                row[f"p_{nm}"] = max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / len(dd))
            rows.append(row)
        for nm in ["f1", "auc"]:
            if rows:
                for r, adj in zip(rows, holm([r[f"p_{nm}"] for r in rows])):
                    r[f"p_{nm}_holm"] = adj
        cc_out += rows
CCR = pd.DataFrame(cc_out)
CCR.to_csv(os.path.join(OUT_DIR, "complete_case_comparisons.csv"), index=False)

for ver, title in [("full", "FULL NP"), ("reduced", "REDUCED NP")]:
    print("\n" + "=" * 90 + f"\nCOMPLETE CASE (no imputation) — {title}: each group vs. NP in participants with its modality data\n" + "=" * 90)
    for task in TASKS:
        t = CCR[(CCR.task == task) & (CCR.np_version == ver)]
        if t.empty:
            continue
        print(f"\n--- {task} ---")
        print(f"{'Group':12s} {'n':>5s} {'F1_NP':>7s} {'F1_group':>8s} {'ΔF1 [95% CI]':>26s} {'p_Holm':>7s}   "
              f"{'AUC_NP':>7s} {'AUC_group':>8s} {'ΔAUC [95% CI]':>26s} {'p_Holm':>7s}")
        for _, q in t.iterrows():
            print(f"{q['group']:12s} {int(q['n']):5d} {q['f1_NP']:7.4f} {q['f1_group']:8.4f} "
                  f"{q['d_f1']:+.4f} [{q['d_f1_lo']:+.4f}, {q['d_f1_hi']:+.4f}] {q['p_f1_holm']:7.3f}   "
                  f"{q['auc_NP']:7.4f} {q['auc_group']:8.4f} "
                  f"{q['d_auc']:+.4f} [{q['d_auc_lo']:+.4f}, {q['d_auc_hi']:+.4f}] {q['p_auc_holm']:7.3f}")

log(f"Done. Results: {OUT_DIR}")
print("For the summary figure, run 12_summary_figure.py.")