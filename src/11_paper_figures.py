#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
makale_sekilleri.py — Makale için yeni / temizlenmiş şekiller (model EĞİTMEZ, birkaç saniye)
==========================================================================================
Üretilen şekiller (görsel içinde başlık YOK; başlık makaledeki altyazıda):
  Fig2_availability_heatmap  : ADNI fazı × tanı içinde MRI / amyloid PET / plazma mevcudiyeti (%)
  Fig3_confusion_roc         : (a) füzyonun satır-normalize karışıklık matrisi, (b) OvR ROC eğrileri
  Fig4_complete_case         : tam veri analizinde makro F1 değişimi (4 sınıf ve EMCI vs LMCI;
                               12 ve 7 NP özelliği) — %95 GA, dolu işaret = Holm p < 0.05
Her şekil 600 dpi PNG + vektörel PDF olarak kaydedilir.

Okur : ADNIMERGE, Fusion/nested_cv_bayraksiz/nested_predictions.csv,
       Fusion/nested_son_analizler/son_tamveri_karsilastirmalar.csv
Yazar: Fusion/makale_sekilleri/   (var olan hiçbir dosyanın üzerine yazmaz)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

ADNI_PATH = os.path.join(DATA_DIR, "ADNIMERGE_11Nov2025.csv")
FUS_DIR   = os.path.join(RESULTS_DIR, "fusion")
PRED_PATH = os.path.join(FUS_DIR, "nested_cv_bayraksiz", "nested_predictions.csv")
CC_PATH   = os.path.join(FUS_DIR, "nested_son_analizler", "son_tamveri_karsilastirmalar.csv")
OUT_DIR   = os.path.join(FUS_DIR, "makale_sekilleri")
os.makedirs(OUT_DIR, exist_ok=True)

NAMES = ["CN", "EMCI", "LMCI", "AD"]
# Okabe–Ito (renk körlüğüne uygun) sınıf renkleri
CLS_COL = {"CN": "#0072B2", "EMCI": "#009E73", "LMCI": "#E69F00", "AD": "#D55E00"}
matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                            "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                            "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                            "pdf.fonttype": 42})

def save(fig, name):
    for ext, kw in [("png", {"dpi": 600}), ("pdf", {})]:
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print("Kaydedildi:", name)

P = pd.read_csv(PRED_PATH)
assert len(P) == 1966

# =========================================================
# FIG 2 — mevcudiyet ısı haritası (faz × tanı)
# =========================================================
adni = pd.read_csv(ADNI_PATH, low_memory=False)
bl = adni[(adni["VISCODE"].astype(str) == "bl") & (adni["DX_bl"].isin(NAMES))][["RID", "DX_bl", "ORIGPROT"]]
D = P.merge(bl, on="RID", how="left")
PH = [("ADNI1", "ADNI-1"), ("ADNIGO", "ADNI-GO"), ("ADNI2", "ADNI-2"), ("ADNI3", "ADNI-3")]
rows, labels, ns = [], [], []
for code, lab in PH:
    for dx in NAMES:
        g = D[(D["ORIGPROT"] == code) & (D["DX_bl"] == dx)]
        if len(g) == 0:
            continue
        rows.append([100 * g["MRI_available"].mean(), 100 * g["PET_available"].mean(),
                     100 * g["BIO_available"].mean()])
        labels.append(f"{lab}  {dx}"); ns.append(len(g))
M = np.array(rows)
fig, ax = plt.subplots(figsize=(4.2, 0.32 * len(M) + 0.9))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(["MRI", "Amyloid PET", "Plasma"])
ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0)
ax.set_yticks(range(len(M))); ax.set_yticklabels([f"{l}  (n = {n})" for l, n in zip(labels, ns)])
ax.tick_params(axis="y", length=0)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                color="white" if M[i, j] > 60 else "black")
# faz sınırları
prev = None
for i, l in enumerate(labels):
    ph = l.split()[0]
    if prev is not None and ph != prev:
        ax.axhline(i - 0.5, color="white", lw=2.5)
    prev = ph
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("Participants with data (%)")
cb.outline.set_visible(False)
save(fig, "Fig2_availability_heatmap")

# =========================================================
# FIG 3 — (a) karışıklık matrisi, (b) ROC
# =========================================================
y = P["label"].values
pred = P["fusion_pred"].values
prob = P[[f"p_{c}" for c in NAMES]].values
cm = confusion_matrix(y, pred, labels=range(4))
cmn = cm / cm.sum(axis=1, keepdims=True)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.05]})
a1.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        a1.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7.5,
                color="white" if cmn[i, j] > 0.6 else "black")
a1.set_xticks(range(4)); a1.set_xticklabels(NAMES); a1.set_yticks(range(4)); a1.set_yticklabels(NAMES)
a1.set_xlabel("Predicted class"); a1.set_ylabel("True class")
for s in a1.spines.values(): s.set_visible(False)
a1.tick_params(length=0)
a1.text(-0.22, 1.04, "a", transform=a1.transAxes, fontsize=11, fontweight="bold")

for c, name in enumerate(NAMES):
    yc = (y == c).astype(int)
    fpr, tpr, _ = roc_curve(yc, prob[:, c])
    a2.plot(fpr, tpr, color=CLS_COL[name], lw=1.4, label=f"{name} vs. rest (AUC = {roc_auc_score(yc, prob[:, c]):.3f})")
a2.plot([0, 1], [0, 1], ls=":", color="grey", lw=0.8)
a2.set_xlim(0, 1); a2.set_ylim(0, 1.01); a2.set_aspect("equal")
a2.set_xlabel("False positive rate"); a2.set_ylabel("True positive rate")
a2.legend(loc="lower right", frameon=False)
# yakınlaştırma (eğriler sol üst köşede yığıldığı için)
ins = a2.inset_axes([0.42, 0.40, 0.42, 0.30])
for c, name in enumerate(NAMES):
    yc = (y == c).astype(int); fpr, tpr, _ = roc_curve(yc, prob[:, c])
    ins.plot(fpr, tpr, color=CLS_COL[name], lw=1.1)
ins.set_xlim(0, 0.2); ins.set_ylim(0.7, 1.0); ins.tick_params(labelsize=6)
for s in ["top", "right"]: ins.spines[s].set_visible(True)
a2.indicate_inset_zoom(ins, edgecolor="grey", lw=0.6)
a2.text(-0.2, 1.04, "b", transform=a2.transAxes, fontsize=11, fontweight="bold")
fig.tight_layout()
save(fig, "Fig3_confusion_roc")

# =========================================================
# FIG 4 — tam veri analizi (forest plot), yalnızca 4 sınıf ve EMCI vs LMCI
# =========================================================
C = pd.read_csv(CC_PATH)
GROUPS = ["NP+MRI", "NP+BIO", "NP+PET", "NP+MRI+PET", "All"]
GLAB = {"NP+MRI": "+MRI", "NP+BIO": "+BIO", "NP+PET": "+PET", "NP+MRI+PET": "+MRI+PET", "All": "All modalities"}
TASKS = [("4-class", "Four-class staging"), ("EMCI vs LMCI", "EMCI vs. LMCI")]
VERS = [("full", "12 NP features", "#0072B2", "o"), ("reduced", "7 NP features (diagnostic tests removed)", "#D55E00", "s")]

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, (task, tlab) in zip(axes, TASKS):
    for k, (ver, vlab, col, mk) in enumerate(VERS):
        sub = C[(C["task"] == task) & (C["np_version"] == ver)].set_index("group")
        for i, g in enumerate(GROUPS):
            if g not in sub.index:
                continue
            r = sub.loc[g]; yy = i + (-0.15 if k == 0 else 0.15)
            sig = r["p_f1_holm"] < 0.05
            ax.plot([r["d_f1_lo"], r["d_f1_hi"]], [yy, yy], color=col, lw=1.2)
            ax.plot(r["d_f1"], yy, marker=mk, ms=5.5, color=col, mfc=col if sig else "white", mew=1.2)
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_yticks(range(len(GROUPS))); ax.set_yticklabels([GLAB[g] for g in GROUPS])
    ax.invert_yaxis(); ax.set_xlabel("Δ macro F1 vs. NP only (95% CI)")
    ax.set_title(tlab, fontsize=9, loc="left")
    n = int(C[(C["task"] == task)]["n"].max())
handles = [Line2D([], [], color=c, marker=m, ls="-", label=l) for _, l, c, m in VERS] + \
          [Line2D([], [], color="black", marker="o", mfc="black", ls="", label="Holm-adjusted p < 0.05"),
           Line2D([], [], color="black", marker="o", mfc="white", ls="", label="Not significant")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
save(fig, "Fig4_complete_case")

print(f"\nHepsi kaydedildi: {OUT_DIR}")
