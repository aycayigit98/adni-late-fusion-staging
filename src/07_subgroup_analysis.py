#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nested_alt_grup.py — Füzyon vs NP: modalite mevcudiyetine göre alt grup analizi
==============================================================================
Yeni model EĞİTMEZ. nested_cv_fusion.py'nin kaydettiği dış-test tahminlerini
(nested_predictions.csv) okur ve füzyon ile NP modülünü, ek modalitesi GERÇEKTEN
bulunan katılımcılarda ayrı ayrı karşılaştırır. Birkaç saniyede biter.

Soru: Füzyon, ek veri bulunan kişilerde NP'den daha mı iyi? (Tüm kohortta etki,
BIO'nun %80'i ve PET'in ~%50'si eksik olduğu için seyreliyor olabilir.)
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

# İkinci argüman verilirse o klasörü okur (ör. döngüsellik analizi klasörü)
import sys
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

IN_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.join(RESULTS_DIR, "fusion", "nested_cv_bayraksiz")  # main (flag-free) model
P = pd.read_csv(os.path.join(IN_DIR, "nested_predictions.csv"))
NAMES = ["CN", "EMCI", "LMCI", "AD"]
rng = np.random.default_rng(42)

groups = {
    "Tüm kohort":                       np.ones(len(P), bool),
    "MRI mevcut":                       P["MRI_available"] == 1,
    "PET mevcut":                       P["PET_available"] == 1,
    "BIO mevcut":                       P["BIO_available"] == 1,
    "MRI + PET mevcut":                 (P["MRI_available"] == 1) & (P["PET_available"] == 1),
    "Dört modalite mevcut":             (P[["MRI_available", "BIO_available", "PET_available"]] == 1).all(1),
    "Yalnızca NP (ek modalite yok)":    (P[["MRI_available", "BIO_available", "PET_available"]] == 0).all(1),
}

rows = []
for g, m in groups.items():
    d = P[np.asarray(m)]
    n = len(d)
    y, yf, yn = d["label"].values, d["fusion_pred"].values, d["np_pred"].values
    counts = "/".join(str((y == c).sum()) for c in range(4))
    if n < 30 or len(np.unique(y)) < 4:
        rows.append({"alt_grup": g, "n": n, "CN/EMCI/LMCI/AD": counts, "not": "çok küçük / sınıf eksik"})
        continue
    f_f = f1_score(y, yf, average="macro"); f_n = f1_score(y, yn, average="macro")
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        diffs.append(f1_score(y[i], yf[i], average="macro") - f1_score(y[i], yn[i], average="macro"))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    rf = recall_score(y, yf, average=None, labels=range(4))
    rn = recall_score(y, yn, average=None, labels=range(4))
    rows.append({"alt_grup": g, "n": n, "CN/EMCI/LMCI/AD": counts,
                 "F1_füzyon": round(f_f, 4), "F1_NP": round(f_n, 4),
                 "fark": round(f_f - f_n, 4), "GA_alt": round(lo, 4), "GA_üst": round(hi, 4),
                 **{f"duy_{c}_füzyon": round(a, 3) for c, a in zip(NAMES, rf)},
                 **{f"duy_{c}_NP": round(b, 3) for c, b in zip(NAMES, rn)}})

R = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R[[c for c in ["alt_grup", "n", "CN/EMCI/LMCI/AD", "F1_füzyon", "F1_NP", "fark",
                     "GA_alt", "GA_üst", "not"] if c in R.columns]].to_string(index=False))
print("\nSınıf bazında duyarlılık (füzyon | NP):")
for _, r in R.dropna(subset=["F1_füzyon"]).iterrows():
    print(f"  {r['alt_grup']:32s} " + "  ".join(
        f"{c}={r[f'duy_{c}_füzyon']:.3f}|{r[f'duy_{c}_NP']:.3f}" for c in NAMES))
out = os.path.join(IN_DIR, "nested_alt_grup.csv")
R.to_csv(out, index=False)
print(f"\nKaydedildi: {out}")
