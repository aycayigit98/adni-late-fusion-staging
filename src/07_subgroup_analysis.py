#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_subgroup_analysis.py — Fusion vs NP by modality-availability subgroup
==============================================================================
Trains no model. Reads the outer-test predictions saved by 05_nested_cv_fusion.py
(nested_predictions.csv) and compares the fusion model with the NP module in participants
who actually have each additional modality. Runs in a few seconds.

Question: is fusion better than NP in participants who have additional data? (In the whole cohort
the effect may be diluted because ~80% of BIO and ~50% of PET data are missing.)
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

# If a folder is given as an argument, reads that folder instead (e.g. the reduced-NP analysis)
import sys
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

IN_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.join(RESULTS_DIR, "fusion", "nested_cv_noflags")  # main (flag-free) model
P = pd.read_csv(os.path.join(IN_DIR, "nested_predictions.csv"))
NAMES = ["CN", "EMCI", "LMCI", "AD"]
rng = np.random.default_rng(42)

groups = {
    "Whole cohort":                     np.ones(len(P), bool),
    "MRI available":                    P["MRI_available"] == 1,
    "PET available":                    P["PET_available"] == 1,
    "BIO available":                    P["BIO_available"] == 1,
    "MRI + PET available":              (P["MRI_available"] == 1) & (P["PET_available"] == 1),
    "All four modalities":              (P[["MRI_available", "BIO_available", "PET_available"]] == 1).all(1),
    "NP only (no extra modality)":      (P[["MRI_available", "BIO_available", "PET_available"]] == 0).all(1),
}

rows = []
for g, m in groups.items():
    d = P[np.asarray(m)]
    n = len(d)
    y, yf, yn = d["label"].values, d["fusion_pred"].values, d["np_pred"].values
    counts = "/".join(str((y == c).sum()) for c in range(4))
    if n < 30 or len(np.unique(y)) < 4:
        rows.append({"subgroup": g, "n": n, "CN/EMCI/LMCI/AD": counts, "note": "too small / class missing"})
        continue
    f_f = f1_score(y, yf, average="macro"); f_n = f1_score(y, yn, average="macro")
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        diffs.append(f1_score(y[i], yf[i], average="macro") - f1_score(y[i], yn[i], average="macro"))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    rf = recall_score(y, yf, average=None, labels=range(4))
    rn = recall_score(y, yn, average=None, labels=range(4))
    rows.append({"subgroup": g, "n": n, "CN/EMCI/LMCI/AD": counts,
                 "F1_fusion": round(f_f, 4), "F1_NP": round(f_n, 4),
                 "diff": round(f_f - f_n, 4), "CI_low": round(lo, 4), "CI_high": round(hi, 4),
                 **{f"sens_{c}_fusion": round(a, 3) for c, a in zip(NAMES, rf)},
                 **{f"sens_{c}_NP": round(b, 3) for c, b in zip(NAMES, rn)}})

R = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R[[c for c in ["subgroup", "n", "CN/EMCI/LMCI/AD", "F1_fusion", "F1_NP", "diff",
                     "CI_low", "CI_high", "note"] if c in R.columns]].to_string(index=False))
print("\nPer-class sensitivity (fusion | NP):")
for _, r in R.dropna(subset=["F1_fusion"]).iterrows():
    print(f"  {r['subgroup']:32s} " + "  ".join(
        f"{c}={r[f'sens_{c}_fusion']:.3f}|{r[f'sens_{c}_NP']:.3f}" for c in NAMES))
out = os.path.join(IN_DIR, "subgroup_analysis.csv")
R.to_csv(out, index=False)
print(f"\nSaved: {out}")
