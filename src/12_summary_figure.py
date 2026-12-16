#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""son_ozet_sekil.py — Tam veri (doldurmasız) modalite katkısı: orman grafiği.
nested_son_analizler.py çıktısından çizilir, saniyeler sürer.
Türkçe sürüm: turkce_sekil.py ile çalıştırın."""
import os
import pandas as pd
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

OUT_DIR = os.path.join(RESULTS_DIR, "fusion", "nested_son_analizler")
C = pd.read_csv(os.path.join(OUT_DIR, "son_tamveri_karsilastirmalar.csv"))
TASKS  = ["4-class", "CN vs MCI", "MCI vs AD", "EMCI vs LMCI", "CN vs AD"]
GROUPS = ["NP+MRI", "NP+BIO", "NP+PET", "NP+MRI+PET", "All"]
GCOL   = {"NP+MRI": "#4CAF50", "NP+BIO": "#FF9800", "NP+PET": "#F44336",
          "NP+MRI+PET": "#795548", "All": "#212121"}

fig, axes = plt.subplots(1, 2, figsize=(15, 11), sharey=True)
for ax, (ver, ttl) in zip(axes, [("full", "Full NP (12 features)"),
                                 ("reduced", "NP without diagnosis-defining tests (7 features)")]):
    labels, ypos, yy = [], [], 0
    for t in TASKS:
        for g in GROUPS:
            r = C[(C.task == t) & (C.np_version == ver) & (C.group == g)]
            if r.empty:
                continue
            r = r.iloc[0]
            sig = r["p_f1_holm"] < 0.05
            ax.errorbar(r["d_f1"], yy, xerr=[[r["d_f1"] - r["d_f1_lo"]], [r["d_f1_hi"] - r["d_f1"]]],
                        fmt="o", color=GCOL[g], ecolor=GCOL[g], elinewidth=1.5, capsize=3,
                        markersize=7, markerfacecolor=GCOL[g] if sig else "white")
            labels.append(f"{t}: {g} (n={int(r['n'])})"); ypos.append(yy); yy += 1
        yy += 0.6
    ax.axvline(0, color="gray", lw=1, ls="--")
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_title(ttl, fontsize=12, fontweight="bold")
    ax.set_xlabel("Δ Macro F1 vs NP only (95% CI)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
h_sig = plt.Line2D([], [], marker="o", color="gray", ls="", markersize=7, label="Holm-adjusted p < 0.05")
h_ns  = plt.Line2D([], [], marker="o", color="gray", markerfacecolor="white", ls="",
                   markersize=7, label="not significant")
axes[1].legend(handles=[h_sig, h_ns], loc="lower right", fontsize=9)
fig.suptitle("Modality Contribution Without Imputation (nested CV, complete cases)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "son_ozet.png"), dpi=300, bbox_inches="tight")
plt.show()
