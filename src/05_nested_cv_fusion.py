"""
05_nested_cv_fusion.py — nested cross-validation of the full late-fusion pipeline
==============================================================
Nested cross-validation of the full pipeline. Optional settings (command-line flags):
  USE_FLAGS  (--flags)      → the fusion model also receives the modality-availability indicators.
               (By default it sees only the 16 scores; missing BIO/PET scores are KNN-imputed from training data.)
  NP_REDUCED (--reduced-np) → tests that define the ADNI diagnosis are removed from the NP module:
               MMSE, CDRSB, LDELTOTAL (+ the MMSE-based ADAS_MMSE_ratio and cog_composite).
               The cohort does not change (n = 1966; filtered on the original 12 features).
  COMPLETE_CASE (--complete-case) → fusion only in participants with complete NP, MRI and PET data
               (no imputation, no indicators, BIO not used).
The output folder is named automatically from the settings, so results are not overwritten.
"""
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nested_cv_fusion.py — Leakage-free nested cross-validation of the full pipeline
==============================================================================
Re-builds the four modality modules from the raw data and evaluates the whole
NP + MRI + BIO + PET late-fusion pipeline with nested cross-validation.

OUTER LOOP (5-fold stratified, on the 1,966-participant fusion cohort)
  The held-out outer fold is NEVER used for any of the steps below.

INNER STEPS (outer-training participants only)
  1. Module hyperparameters (MRI, BIO, PET: RandomizedSearchCV, 40 iterations,
     5-fold GroupKFold, macro F1 — identical to the module scripts; NP: fixed).
  2. Fusion-training features = inner OOF OvR scores of each module
     (5-fold GroupKFold within the outer-training participants).
  3. Fusion pipeline, fitted on outer-training participants only:
       - NP and modality scores standardised, KNN imputation (k = 10) of
         missing BIO / PET scores (scaler + imputer fitted on training data;
         held-out participants are imputed from training neighbours only)
       - median imputation of missing MRI scores
       - model selection (LR, XGB, ET, tuned ET, soft voting) and ET
         hyperparameter search with inner 5-fold stratified CV
  4. Modules are refitted on all outer-training participants and score the
     held-out fold; the selected fusion model classifies it.

Module participants outside the fusion cohort (no complete NP data) are never
in a held-out fold; they are used only for module training, exactly as in the
original pipeline.

Outputs (OUT_DIR): nested_summary.csv, nested_fold_details.csv,
                   nested_predictions.csv, nested_module_results.csv
Reads raw data only. Does NOT overwrite any existing score file or figure.
Expected run time: ~1–2 hours (mostly hyperparameter searches).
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
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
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
# ====== SETTINGS ======
# Main analysis (paper): no flags, full NP module, imputation.
# Variants: python 05_nested_cv_fusion.py --flags | --reduced-np | --complete-case
USE_FLAGS     = "--flags" in sys.argv
NP_REDUCED    = "--reduced-np" in sys.argv
COMPLETE_CASE = "--complete-case" in sys.argv   # True → fusion only in participants with complete NP + MRI + PET data
                        #        (no imputation, no indicators, BIO not used)
if COMPLETE_CASE:
    USE_FLAGS = False
# =====================
OUT_DIR     = (os.path.join(RESULTS_DIR, "fusion", "nested_cv")
               + ("" if USE_FLAGS else "_noflags") + ("_reducedNP" if NP_REDUCED else "") + ("_completecase" if COMPLETE_CASE else ""))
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
if NP_REDUCED:
    NP_FEATS = [f for f in NP_FEATS
                if f not in ["MMSE", "CDRSB", "LDELTOTAL", "ADAS_MMSE_ratio", "cog_composite"]]
log(f"SETTINGS: USE_FLAGS={USE_FLAGS}, NP_REDUCED={NP_REDUCED} | NP features ({len(NP_FEATS)})")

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
# SANITY CHECK: reproduce the existing NP OOF scores (no tuning involved)
# =========================
if os.path.exists(NP_SCORES) and not NP_REDUCED:
    log("Sanity check: reproducing NP module OOF scores on the full NP cohort...")
    s = MODULES["NP"]
    oof = ovr_oof(s["fixed"], False, s["df"][NP_FEATS].values, s["df"]["label"].values,
                  s["df"]["RID"].values)
    ref = pd.read_csv(NP_SCORES).set_index("RID").loc[s["df"]["RID"],
            ["NP_cn_score", "NP_emci_score", "NP_lmci_score", "NP_ad_score"]].values
    log(f"  max |difference| vs neuropsych_scores.csv = {np.abs(oof - ref).max():.6f} "
        f"(≈0 means the module is rebuilt identically)")

# =========================
# FUSION PIPELINE
# =========================
def cols(p):
    return [f"{p}_{c}_score" for c in ["cn", "emci", "lmci", "ad"]]
SCORE_COLS = cols("NP") + cols("MRI") + cols("BIO") + cols("PET")
FLAG_COLS  = ["NP_available", "MRI_available", "BIO_available", "PET_available"]
ALL_COLS   = SCORE_COLS + (FLAG_COLS if USE_FLAGS else [])
if COMPLETE_CASE:
    ALL_COLS = cols("NP") + cols("MRI") + cols("PET")   # no missing values → the KNN step does nothing
NP_IDX  = tuple(range(0, 4))
BIO_IDX = tuple(range(8, 12))
PET_IDX = tuple(range(12, 16))

class BlockKNNImputer(BaseEstimator, TransformerMixin):
    """KNN imputation of BIO and PET score blocks in the (standardised) NP score space.
    Scaler and imputer are fitted on training rows only; at transform time held-out
    rows are imputed from training neighbours only."""
    def __init__(self, np_idx=NP_IDX, blocks=(BIO_IDX, PET_IDX), n_neighbors=10):
        self.np_idx = np_idx
        self.blocks = blocks
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.models_ = []
        for b in self.blocks:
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

def fpipe(model):
    return Pipeline([("knn", BlockKNNImputer(blocks=() if COMPLETE_CASE else (BIO_IDX, PET_IDX))),
                     ("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("model", model)])

ET_GRID = {"model__n_estimators": [300, 500, 700, 1000], "model__max_depth": [None, 10, 20, 30],
           "model__min_samples_leaf": [1, 2, 4, 8], "model__max_features": ["sqrt", "log2", 0.5, 0.7]}

def fusion_select_and_fit(X, y):
    wd = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=y)))
    cv = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=RANDOM_STATE)
    lr  = lambda: LogisticRegression(max_iter=5000, class_weight=wd, C=1.0, random_state=RANDOM_STATE)
    xgb = lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, eval_metric="mlogloss",
                                random_state=RANDOM_STATE, n_jobs=-1)
    et  = lambda **p: ExtraTreesClassifier(class_weight=wd, random_state=RANDOM_STATE, n_jobs=-1,
                                           **({"n_estimators": 500, "max_features": "sqrt"} if not p else p))
    search = RandomizedSearchCV(fpipe(et()), ET_GRID, n_iter=N_ITER_ET, cv=cv, scoring="f1_macro",
                                random_state=RANDOM_STATE, n_jobs=-1, refit=False)
    search.fit(X, y)
    etp = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    cands = {
        "Logistic Regression": fpipe(lr()),
        "XGBoost":             fpipe(xgb()),
        "ExtraTrees (default)": fpipe(et()),
        "ExtraTrees (tuned)":  fpipe(et(**etp)),
    }
    cands["Soft Voting Ensemble"] = VotingClassifier(
        [("lr", fpipe(lr())), ("xgb", fpipe(xgb())), ("et", fpipe(et(**etp)))], voting="soft")
    scores = {n: cross_val_score(m, X, y, cv=cv, scoring="f1_macro", n_jobs=-1).mean()
              for n, m in cands.items()}
    best = max(scores, key=scores.get)
    model = cands[best].fit(X, y)
    return model, best, etp, scores

# =========================
# NESTED CV
# =========================
fus = np_df[["RID", "DX_bl", "label"]].reset_index(drop=True)
if COMPLETE_CASE:
    MODULES.pop("BIO", None)
    keep_rids = set(mri_df["RID"]) & set(pet_df["RID"])
    fus = fus[fus["RID"].isin(keep_rids)].reset_index(drop=True)
    log(f"COMPLETE-CASE fusion cohort (NP+MRI+PET): {len(fus)} participants | "
        + " / ".join(f"{c}={int((fus['label'] == i).sum())}" for i, c in enumerate(TARGET_NAMES)))
y_all = fus["label"].values
rids  = fus["RID"].values
outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=RANDOM_STATE)

pred_rows, fold_rows = [], []
mod_test_scores = {m: [] for m in MODULES}

for k, (tr_i, te_i) in enumerate(outer.split(rids, y_all), start=1):
    log(f"===== OUTER FOLD {k}/{N_OUTER}: train={len(tr_i)}, test={len(te_i)} =====")
    test_rids  = set(rids[te_i])
    F_tr = pd.DataFrame(np.nan, index=rids[tr_i], columns=SCORE_COLS)
    F_te = pd.DataFrame(np.nan, index=rids[te_i], columns=SCORE_COLS)
    fold_info = {"fold": k}

    for m, s in MODULES.items():
        d = s["df"]
        d_tr = d[~d["RID"].isin(test_rids)].reset_index(drop=True)
        d_te = d[d["RID"].isin(test_rids)].reset_index(drop=True)
        assert not (set(d_tr["RID"]) & test_rids), "Leakage: held-out participant in training set"
        Xtr, ytr, gtr = d_tr[s["feats"]].values, d_tr["label"].values, d_tr["RID"].values
        params = tune_module(s, Xtr, ytr, gtr)
        oof = ovr_oof(params, s["imputer"], Xtr, ytr, gtr)
        keep = np.isin(d_tr["RID"].values, F_tr.index)
        F_tr.loc[d_tr["RID"].values[keep], cols(m)] = oof[keep]
        if len(d_te):
            p = ovr_fit_predict(params, s["imputer"], Xtr, ytr, d_te[s["feats"]].values)
            F_te.loc[d_te["RID"].values, cols(m)] = p
            mod_test_scores[m].append(pd.DataFrame(p, columns=cols(m)).assign(
                RID=d_te["RID"].values, label=d_te["label"].values, fold=k))
        fold_info[f"{m}_params"] = str(params)
        log(f"  {m}: train={len(d_tr)}, test={len(d_te)}, params={params}")

    for F in (F_tr, F_te):
        F["NP_available"]  = 1
        F["MRI_available"] = F["MRI_cn_score"].notna().astype(int)
        F["BIO_available"] = F["BIO_cn_score"].notna().astype(int)
        F["PET_available"] = F["PET_cn_score"].notna().astype(int)

    log("  Fusion: ET search + model selection on outer-training participants...")
    model, best, etp, cand_scores = fusion_select_and_fit(F_tr[ALL_COLS].values, y_all[tr_i])
    proba = model.predict_proba(F_te[ALL_COLS].values)
    pred  = proba.argmax(axis=1)
    np_pred = F_te[cols("NP")].values.argmax(axis=1)
    y_te = y_all[te_i]

    fold_info.update({"selected_model": best, "et_params": str(etp),
                      **{f"inner_{n}": round(v, 4) for n, v in cand_scores.items()},
                      "fusion_macro_f1": f1_score(y_te, pred, average="macro"),
                      "np_macro_f1": f1_score(y_te, np_pred, average="macro")})
    fold_rows.append(fold_info)
    log(f"  Selected: {best} | outer-test macro F1 fusion={fold_info['fusion_macro_f1']:.4f} "
        f"NP={fold_info['np_macro_f1']:.4f}")

    pr = pd.DataFrame(proba, columns=[f"p_{c}" for c in TARGET_NAMES])
    pr["RID"], pr["label"], pr["fold"] = rids[te_i], y_te, k
    pr["fusion_pred"], pr["np_pred"] = pred, np_pred
    pr[cols("NP")] = F_te[cols("NP")].values
    pr[FLAG_COLS] = F_te[FLAG_COLS].values
    pred_rows.append(pr)

# =========================
# RESULTS
# =========================
P = pd.concat(pred_rows, ignore_index=True)
FR = pd.DataFrame(fold_rows)
y, yf, yn = P["label"].values, P["fusion_pred"].values, P["np_pred"].values

def summary(name, y_true, y_pred, scores):
    rec = recall_score(y_true, y_pred, average=None)
    return {"model": name, "n": len(y_true),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "balanced_acc": balanced_accuracy_score(y_true, y_pred),
            "kappa": cohen_kappa_score(y_true, y_pred),
            "macro_auc": roc_auc_score(y_true, scores, multi_class="ovr", average="macro")
                         if scores.shape[1] == 4 else np.nan,
            **{f"sens_{c}": r for c, r in zip(TARGET_NAMES, rec)}}

rows = [summary("Fusion (nested)", y, yf, P[[f"p_{c}" for c in TARGET_NAMES]].values)]
# NP baseline AUC: mean of per-class OvR AUCs (as in the module scripts)
np_auc = np.mean([roc_auc_score((y == c).astype(int), P[cols("NP")[c]]) for c in range(4)])
r = summary("NP module (nested)", y, yn, np.zeros((len(y), 1))); r["macro_auc"] = np_auc
rows.append(r)

# module-only results on fusion-cohort participants with real data for that modality
mod_rows = []
for m in MODULES:
    if not mod_test_scores[m]:
        continue
    M = pd.concat(mod_test_scores[m], ignore_index=True)
    sc = M[cols(m)].values
    yy = M["label"].values
    mod_rows.append({"module": m, "n": len(M),
                     "macro_f1": f1_score(yy, sc.argmax(1), average="macro"),
                     "kappa": cohen_kappa_score(yy, sc.argmax(1)),
                     "macro_auc": np.mean([roc_auc_score((yy == c).astype(int), sc[:, c]) for c in range(4)])})

# bootstrap: fusion vs NP module, paired on the same participants
rng = np.random.default_rng(RANDOM_STATE)
diffs = []
for _ in range(N_BOOT):
    i = rng.integers(0, len(y), len(y))
    diffs.append(f1_score(y[i], yf[i], average="macro") - f1_score(y[i], yn[i], average="macro"))
diffs = np.array(diffs)
lo, hi = np.percentile(diffs, [2.5, 97.5])

print("\n" + "=" * 70)
print("NESTED CV RESULTS (pooled outer-test predictions, n = %d)" % len(y))
print("=" * 70)
for r in rows:
    print(f"\n{r['model']}")
    print(f"  Macro F1={r['macro_f1']:.4f}  BalAcc={r['balanced_acc']:.4f}  "
          f"Kappa={r['kappa']:.4f}  Macro AUC={r['macro_auc']:.4f}")
    print("  Sensitivity: " + "  ".join(f"{c}={r[f'sens_{c}']:.3f}" for c in TARGET_NAMES))
print("\nFusion confusion matrix:\n", confusion_matrix(y, yf))
print("NP module confusion matrix:\n", confusion_matrix(y, yn))
print(f"\nPer-fold macro F1 — fusion: {FR['fusion_macro_f1'].mean():.4f} ± {FR['fusion_macro_f1'].std():.4f}"
      f" | NP: {FR['np_macro_f1'].mean():.4f} ± {FR['np_macro_f1'].std():.4f}")
print(f"Selected fusion model per fold: {list(FR['selected_model'])}")
print(f"\nFusion − NP macro F1 (bootstrap, {N_BOOT}): {diffs.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
print("\nModule-only results (fusion-cohort participants with real data, nested):")
for r in mod_rows:
    print(f"  {r['module']:4s} n={r['n']:5d}  Macro F1={r['macro_f1']:.4f}  "
          f"Kappa={r['kappa']:.4f}  Macro AUC={r['macro_auc']:.4f}")
print("\nReference (main nested analysis, 12 NP features): fusion 0.861, NP 0.853, difference +0.008")

S = pd.DataFrame(rows)
S["boot_diff_mean"], S["boot_ci_low"], S["boot_ci_high"] = diffs.mean(), lo, hi
S.to_csv(os.path.join(OUT_DIR, "nested_summary.csv"), index=False)
FR.to_csv(os.path.join(OUT_DIR, "nested_fold_details.csv"), index=False)
P.to_csv(os.path.join(OUT_DIR, "nested_predictions.csv"), index=False)
pd.DataFrame(mod_rows).to_csv(os.path.join(OUT_DIR, "nested_module_results.csv"), index=False)
log(f"Done. Results saved to: {OUT_DIR}")