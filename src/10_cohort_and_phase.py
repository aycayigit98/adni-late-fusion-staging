#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_cohort_and_phase.py — (1) Participant characteristics table  (2) ADNI phase checks
=============================================================================
Trains no model. Reads ADNIMERGE + nested_cv_noflags/nested_predictions.csv. Runs in a few seconds.

(1) Per class in the fusion cohort (n = 1966): age, sex, education, APOE ε4 carriage,
    MMSE, CDR-SB, ADAS-13 + group comparison tests (continuous: Kruskal–Wallis; categorical: chi-square).
(2) ADNI phase (ORIGPROT = original enrolment protocol):
    a) Diagnosis × phase cross-table (how EMCI/LMCI labels are distributed across phases)
    b) PET / BIO / MRI availability within phase × diagnosis (does the PET difference come from phase?)
    c) Fusion and NP performance by phase (nested outer-test predictions)

Outputs: fusion/cohort_and_phase/ (CSV).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, recall_score

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

ADNI_PATH = os.path.join(DATA_DIR, "ADNIMERGE_11Nov2025.csv")
FUS_DIR   = os.path.join(RESULTS_DIR, "fusion")
PRED_PATH = os.path.join(FUS_DIR, "nested_cv_noflags", "nested_predictions.csv")
OUT_DIR   = os.path.join(FUS_DIR, "cohort_and_phase")
os.makedirs(OUT_DIR, exist_ok=True)
NAMES = ["CN", "EMCI", "LMCI", "AD"]

adni = pd.read_csv(ADNI_PATH, low_memory=False)
base = adni[(adni["VISCODE"].astype(str) == "bl") & (adni["DX_bl"].isin(NAMES))].copy()
P = pd.read_csv(PRED_PATH)
df = P.merge(base, on="RID", how="left", suffixes=("", "_adni"))
assert len(df) == 1966 and df["DX_bl"].notna().all(), "Cohort does not match the expected size"
df["DX_bl"] = pd.Categorical(df["DX_bl"], NAMES, ordered=True)
print(f"Fusion cohort: {len(df)}")

# =========================
# (1) PARTICIPANT CHARACTERISTICS
# =========================
cont = [("Age, years", "AGE"), ("Education, years", "PTEDUCAT"),
        ("MMSE", "MMSE"), ("CDR-SB", "CDRSB"), ("ADAS-13", "ADAS13")]
rows = [{"Characteristic": "n", **{c: str((df["DX_bl"] == c).sum()) for c in NAMES}, "p": ""}]
for lab, col in cont:
    x = pd.to_numeric(df[col], errors="coerce")
    r = {"Characteristic": f"{lab}, mean (SD)"}
    for c in NAMES:
        v = x[df["DX_bl"] == c].dropna(); r[c] = f"{v.mean():.1f} ({v.std():.1f})"
    groups = [x[df["DX_bl"] == c].dropna() for c in NAMES]
    r["p"] = stats.kruskal(*groups).pvalue
    miss = x.isna().sum()
    if miss: r["Characteristic"] += f" [missing: {miss}]"
    rows.append(r)

def cat_row(label, mask_series):
    r = {"Characteristic": label}
    tab = []
    for c in NAMES:
        m = mask_series[df["DX_bl"] == c].dropna()
        k, n = int(m.sum()), len(m)
        r[c] = f"{k} ({100 * k / n:.1f}%)"; tab.append([k, n - k])
    r["p"] = stats.chi2_contingency(np.array(tab))[1]
    miss = mask_series.isna().sum()
    if miss: r["Characteristic"] += f" [missing: {miss}]"
    return r

rows.append(cat_row("Female, n (%)", (df["PTGENDER"] == "Female").astype(float)))
apoe = pd.to_numeric(df["APOE4"], errors="coerce")
rows.append(cat_row("APOE ε4 carrier, n (%)", (apoe > 0).astype(float).where(apoe.notna())))
for m, lab in [("MRI_available", "MRI available"), ("PET_available", "Amyloid PET available"),
               ("BIO_available", "Plasma available")]:
    rows.append(cat_row(f"{lab}, n (%)", df[m].astype(float)))

T1 = pd.DataFrame(rows)
T1["p"] = T1["p"].apply(lambda v: v if v == "" else ("<0.001" if v < 0.001 else f"{v:.3f}"))
T1.to_csv(os.path.join(OUT_DIR, "participant_characteristics.csv"), index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print("\n" + "=" * 90 + "\n(1) PARTICIPANT CHARACTERISTICS (fusion cohort)\n" + "=" * 90)
print(T1.to_string(index=False))

# =========================
# (2) ADNI PHASE
# =========================
ph = "ORIGPROT" if "ORIGPROT" in df.columns else "COLPROT"
print("\n" + "=" * 90 + f"\n(2a) DIAGNOSIS × PHASE ({ph})\n" + "=" * 90)
ct = pd.crosstab(df["DX_bl"], df[ph], margins=True)
print(ct.to_string()); ct.to_csv(os.path.join(OUT_DIR, "diagnosis_by_phase.csv"))

print("\n" + "=" * 90 + "\n(2b) MODALITY AVAILABILITY (%) — phase × diagnosis\n" + "=" * 90)
av = (df.groupby([ph, "DX_bl"], observed=True)[["MRI_available", "PET_available", "BIO_available"]]
        .agg(["mean", "size"]))
av_pct = df.groupby([ph, "DX_bl"], observed=True)[["MRI_available", "PET_available", "BIO_available"]].mean().mul(100).round(1)
av_pct["n"] = df.groupby([ph, "DX_bl"], observed=True).size()
print(av_pct.to_string()); av_pct.to_csv(os.path.join(OUT_DIR, "availability_by_phase_diagnosis.csv"))

print("\n" + "=" * 90 + "\n(2c) PERFORMANCE BY PHASE (nested outer-test predictions)\n" + "=" * 90)
perf = []
for g, d in df.groupby(ph):
    y, yf, yn = d["label"].values, d["fusion_pred"].values, d["np_pred"].values
    labs = sorted(np.unique(y))
    r = {"phase": g, "n": len(d), "classes_present": "/".join(NAMES[i] for i in labs),
         "acc_fusion": (y == yf).mean(), "acc_NP": (y == yn).mean(),
         "macroF1_fusion(present classes)": f1_score(y, yf, labels=labs, average="macro"),
         "macroF1_NP(present classes)": f1_score(y, yn, labels=labs, average="macro")}
    for i in labs:
        r[f"sens_{NAMES[i]}_fusion"] = recall_score(y, yf, labels=[i], average=None)[0]
        r[f"sens_{NAMES[i]}_NP"] = recall_score(y, yn, labels=[i], average=None)[0]
    perf.append(r)
PF = pd.DataFrame(perf); PF.to_csv(os.path.join(OUT_DIR, "performance_by_phase.csv"), index=False)
print(PF.round(3).T.to_string())

# LMCI: from ADNI-1 or later phases? (same diagnostic label, different phase)
lm = df[df["DX_bl"] == "LMCI"]
print("\nLMCI sensitivity by phase (fusion | NP):")
for g, d in lm.groupby(ph):
    print(f"  {g:8s} n={len(d):4d}  fusion={(d['fusion_pred'] == 2).mean():.3f}  NP={(d['np_pred'] == 2).mean():.3f}  "
          f"PET available={100 * d['PET_available'].mean():.1f}%")
print(f"\nSaved: {OUT_DIR}")
