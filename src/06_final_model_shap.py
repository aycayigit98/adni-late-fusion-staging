#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fusion_final.py — Tezin SON füzyon kodu (sızıntısız, bayraksız)
================================================================
Eski fusion_classifier (2).py'nin yerini alır. İki bölümden oluşur:

BÖLÜM A — PERFORMANS (iç içe çapraz doğrulama sonuçlarından)
  nested_cv_fusion_ayarli.py'nin USE_FLAGS=False, NP_REDUCED=False ayarıyla
  ürettiği dış-test tahminlerini (nested_cv_bayraksiz/nested_predictions.csv)
  okur; yeni model EĞİTMEZ. Tezde raporlanacak TÜM performans sayıları buradan:
    - makro F1, dengeli doğruluk, kappa, makro AUC, sınıf bazında AUC,
      duyarlılık ve özgüllük (füzyon ve NP modülü)
    - füzyon − NP farkı için bootstrap %95 GA
    - aday füzyon modellerinin iç-CV karşılaştırması (sızıntısız model seçimi)
  Şekiller: fusion_02 (karışıklık matrisi), fusion_03 (normalize), fusion_04 (ROC)

BÖLÜM B — YORUM (tüm veriyle eğitilen son model; performans ölçmek için DEĞİL)
  Modül skor dosyalarını okur. Veri sızıntısını önlemek için:
    - KNN doldurma tüm veride DEĞİL, pipeline içinde (her CV katında yalnızca
      eğitim verisine) uygulanır
    - KNN'den önce NP skorları standartlaştırılır
    - mevcudiyet bayrakları KULLANILMAZ (yalnızca 16 skor)
  Şekiller: fusion_01 (modalite kapsamı), fusion_05 (ablasyon),
            fusion_06–08 (SHAP arı kovanı, çubuk, şelale)

Çıktılar: OUT_DIR (eski Fusion klasöründeki şekillerin üzerine yazılmaz)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (f1_score, balanced_accuracy_score, cohen_kappa_score,
                             roc_auc_score, roc_curve, auc, confusion_matrix,
                             classification_report, recall_score)
from sklearn.utils.class_weight import compute_class_weight

# =========================
# YOLLAR
# =========================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SCORES_DIR, RESULTS_DIR  # set these paths in config.py

BASE       = os.path.join(RESULTS_DIR, "fusion")
NESTED_DIR = os.path.join(BASE, "nested_cv_bayraksiz")
SCORES_DIR = SCORES_DIR
OUT_DIR    = os.path.join(BASE, "final")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_BOOT       = 2000
TARGET_NAMES = ["CN", "EMCI", "LMCI", "AD"]
COLORS       = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

def cols(p):
    return [f"{p}_{c}_score" for c in ["cn", "emci", "lmci", "ad"]]

# ######################################################################
# BÖLÜM A — PERFORMANS (nested CV dış-test tahminleri)
# ######################################################################
print("=" * 70)
print("BÖLÜM A — PERFORMANS (iç içe çapraz doğrulama, bayraksız)")
print("=" * 70)

P  = pd.read_csv(os.path.join(NESTED_DIR, "nested_predictions.csv"))
FR = pd.read_csv(os.path.join(NESTED_DIR, "nested_fold_details.csv"))
y      = P["label"].values
proba  = P[[f"p_{c}" for c in TARGET_NAMES]].values
yf     = P["fusion_pred"].values
yn     = P["np_pred"].values
np_sc  = P[cols("NP")].values
print(f"Katılımcı: {len(P)} | dış kat: {P['fold'].nunique()}")

def report(name, y_true, y_pred, scores):
    cm = confusion_matrix(y_true, y_pred)
    aucs = [roc_auc_score((y_true == c).astype(int), scores[:, c]) for c in range(4)]
    out = {"model": name,
           "macro_f1": f1_score(y_true, y_pred, average="macro"),
           "balanced_acc": balanced_accuracy_score(y_true, y_pred),
           "kappa": cohen_kappa_score(y_true, y_pred),
           "macro_auc": float(np.mean(aucs))}
    print(f"\n--- {name} ---")
    print(f"Makro F1={out['macro_f1']:.4f}  Dengeli doğruluk={out['balanced_acc']:.4f}  "
          f"Kappa={out['kappa']:.4f}  Makro AUC={out['macro_auc']:.4f}")
    for i, c in enumerate(TARGET_NAMES):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp; tn = cm.sum() - tp - fn - fp
        out[f"sens_{c}"] = tp / (tp + fn); out[f"spec_{c}"] = tn / (tn + fp); out[f"auc_{c}"] = aucs[i]
        print(f"  {c:5s}: Duyarlılık={out[f'sens_{c}']:.3f}  Özgüllük={out[f'spec_{c}']:.3f}  AUC={aucs[i]:.3f}")
    print(classification_report(y_true, y_pred, target_names=TARGET_NAMES, digits=3))
    print("Karışıklık matrisi:\n", cm)
    return out, cm

res_f, cm_f = report("Füzyon (iç içe ÇD, bayraksız)", y, yf, proba)
res_n, cm_n = report("NP modülü (iç içe ÇD)", y, yn, np_sc)

# bootstrap fark (nested script ile aynı tohum ve yöntem)
rng = np.random.default_rng(RANDOM_STATE)
d = []
for _ in range(N_BOOT):
    i = rng.integers(0, len(y), len(y))
    d.append(f1_score(y[i], yf[i], average="macro") - f1_score(y[i], yn[i], average="macro"))
lo, hi = np.percentile(d, [2.5, 97.5])
print(f"\nFüzyon − NP makro F1: {res_f['macro_f1'] - res_n['macro_f1']:+.4f}  "
      f"%95 GA [{lo:+.4f}, {hi:+.4f}]")

# kat bazında
print("\nKat bazında makro F1 (füzyon | NP):")
for _, r in FR.iterrows():
    print(f"  Kat {int(r['fold']) if 'fold' in FR.columns else _ + 1}: "
          f"{r['fusion_macro_f1']:.4f} | {r['np_macro_f1']:.4f}   seçilen: {r['selected_model']}")

# aday modellerin iç-CV karşılaştırması (sızıntısız)
inner = [c for c in FR.columns if c.startswith("inner_")]
if inner:
    print("\nAday füzyon modelleri — iç çapraz doğrulama makro F1 (5 dış katın ortalaması ± SS):")
    comp = pd.DataFrame({"model": [c.replace("inner_", "") for c in inner],
                         "mean": [FR[c].mean() for c in inner],
                         "sd":   [FR[c].std() for c in inner]}).sort_values("mean", ascending=False)
    for _, r in comp.iterrows():
        print(f"  {r['model']:25s}: {r['mean']:.4f} ± {r['sd']:.4f}")
    comp.to_csv(os.path.join(OUT_DIR, "final_model_karsilastirma.csv"), index=False)

pd.DataFrame([res_f, res_n]).to_csv(os.path.join(OUT_DIR, "final_performans.csv"), index=False)

# ---- Şekil 2 & 3: karışıklık matrisleri ----
for fname, mat, fmt, title in [
    ("fusion_02_confusion_matrix.png", cm_f, "d",
     f"Fusion — Confusion Matrix (nested CV)\n"
     f"Macro F1={res_f['macro_f1']:.3f}  |  Kappa={res_f['kappa']:.3f}  |  n={len(y)}"),
    ("fusion_03_confusion_matrix_norm.png", cm_f / cm_f.sum(axis=1, keepdims=True), ".2f",
     "Fusion — Normalized Confusion Matrix (nested CV)\nEach row sums to 1.0 (= recall per class)"),
]:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(mat, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES, ax=ax,
                linewidths=0.5, linecolor="white",
                **({"vmin": 0, "vmax": 1} if fmt != "d" else {}),
                annot_kws={"size": 13, "weight": "bold"})
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, fname), dpi=300)
    plt.show()
    print(f"  Kaydedildi: {fname}")

# ---- Şekil 4: ROC ----
fig, ax = plt.subplots(figsize=(7, 6))
fprs, tprs = [], []
for i, (c, col) in enumerate(zip(TARGET_NAMES, COLORS)):
    fpr, tpr, _ = roc_curve((y == i).astype(int), proba[:, i])
    fprs.append(fpr); tprs.append(tpr)
    ax.plot(fpr, tpr, lw=2, color=col, label=f"{c} vs rest  (AUC = {res_f[f'auc_{c}']:.3f})")
all_fpr = np.unique(np.concatenate(fprs))
mean_tpr = np.mean([np.interp(all_fpr, f, t) for f, t in zip(fprs, tprs)], axis=0)
ax.plot(all_fpr, mean_tpr, "k--", lw=2.5, label=f"Macro average  (AUC = {res_f['macro_auc']:.3f})")
ax.plot([0, 1], [0, 1], ":", lw=1, color="gray", label="Random classifier")
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("Fusion — Multiclass ROC Curves (nested CV)", fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fusion_04_roc_curves.png"), dpi=300)
plt.show()
print("  Kaydedildi: fusion_04_roc_curves.png")

# ######################################################################
# BÖLÜM B — YORUM (son model, sızıntısız pipeline, bayraksız)
# ######################################################################
print("\n" + "=" * 70)
print("BÖLÜM B — SON MODEL: modalite kapsamı, ablasyon, SHAP")
print("=" * 70)

np_s  = pd.read_csv(os.path.join(SCORES_DIR, "neuropsych_scores.csv"))
mri_s = pd.read_csv(os.path.join(SCORES_DIR, "mri_ovr_scores.csv"))
bio_s = pd.read_csv(os.path.join(SCORES_DIR, "biomarker_ovr_scores.csv"))
pet_s = pd.read_csv(os.path.join(SCORES_DIR, "pet_ovr_scores.csv"))

fusion = np_s[["RID", "DX_bl"] + cols("NP")].copy()
for df_, p in [(mri_s, "MRI"), (bio_s, "BIO"), (pet_s, "PET")]:
    fusion = fusion.merge(df_[["RID"] + cols(p)], on="RID", how="left")
fusion["label"] = fusion["DX_bl"].map({c: i for i, c in enumerate(TARGET_NAMES)})

SCORE = cols("NP") + cols("MRI") + cols("BIO") + cols("PET")   # 16 özellik, bayrak yok
X  = fusion[SCORE]
yB = fusion["label"].values
avail = {m: int(fusion[cols(m)[0]].notna().sum()) for m in ["NP", "MRI", "BIO", "PET"]}
print(f"Füzyon kohortu: {len(fusion)} | mevcut veri: {avail}")
print(f"Eksik değer (doldurma öncesi): {int(X.isna().sum().sum())}  ← doldurma pipeline içinde yapılır")

wd = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=yB)))
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

class BlockKNNImputer(BaseEstimator, TransformerMixin):
    """BIO ve PET skor bloklarını, standartlaştırılmış NP skor uzayında KNN ile doldurur.
    Ölçekleyici ve KNN yalnızca fit() verisinde (eğitim katı) öğrenilir."""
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

def make_pipe(model, feat_cols):
    """KNN (BIO/PET, NP uzayında) → medyan (MRI ve NP'siz gruplar) → ölçekleme → model"""
    idx = lambda p: tuple(i for i, c in enumerate(feat_cols) if c.startswith(p + "_"))
    blocks = tuple(b for b in (idx("BIO"), idx("PET")) if b)
    return Pipeline([("knn", BlockKNNImputer(np_idx=idx("NP"), blocks=blocks)),
                     ("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("model", model)])

# ---- Şekil 1: modalite kapsamı ----
labels_m = ["NP\n(Neuropsych)", "MRI\n(Volumetrics)", "BIO\n(Plasma)", "PET\n(Amyloid)"]
counts = [avail[m] for m in ["NP", "MRI", "BIO", "PET"]]
total = len(fusion)
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(labels_m, counts, color=COLORS, edgecolor="white", linewidth=0.8)
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
            f"{cnt}\n({100 * cnt / total:.0f}%)", ha="center", va="bottom",
            fontsize=10, fontweight="bold")
ax.axhline(total, color="gray", linestyle="--", lw=1.5, label=f"Total patients (n={total})")
ax.set_title("Modality Availability Across All Patients", fontsize=13, fontweight="bold")
ax.set_ylabel("Number of Patients")
ax.set_ylim(0, total * 1.2)
ax.legend(fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fusion_01_modality_coverage.png"), dpi=300)
plt.show()
print("  Kaydedildi: fusion_01_modality_coverage.png")

# ---- Son model: ExtraTrees (iç içe ÇD'de 5 katın 4'ünde seçilen model) ----
print("\nSon model için ExtraTrees hiperparametre araması (30 iterasyon, KNN her katın içinde)...")
ET_GRID = {"model__n_estimators": [300, 500, 700, 1000], "model__max_depth": [None, 10, 20, 30],
           "model__min_samples_leaf": [1, 2, 4, 8], "model__max_features": ["sqrt", "log2", 0.5, 0.7]}
search = RandomizedSearchCV(
    make_pipe(ExtraTreesClassifier(n_estimators=500, max_features="sqrt", class_weight=wd,
                                   random_state=RANDOM_STATE, n_jobs=-1), SCORE),
    ET_GRID, n_iter=30, cv=cv5, scoring="f1_macro",
    random_state=RANDOM_STATE, n_jobs=-1, refit=True)
search.fit(X, yB)
final = search.best_estimator_
print(f"  En iyi parametreler: { {k.replace('model__', ''): v for k, v in search.best_params_.items()} }")
print("  (Not: bu modelin CV skoru tezde RAPORLANMAZ; performans Bölüm A'daki iç içe ÇD sonucudur.)")

# ---- Şekil 5: ablasyon (Lojistik Regresyon, doldurma her katın içinde) ----
print("\nAblasyon (Lojistik Regresyon, 5 katlı CV; KNN yalnızca NP içeren gruplarda, diğerlerinde medyan):")
NPc, MRIc, BIOc, PETc = cols("NP"), cols("MRI"), cols("BIO"), cols("PET")
groups = {
    "NP only": NPc, "MRI only": MRIc, "BIO only": BIOc, "PET only": PETc,
    "NP + MRI": NPc + MRIc, "NP + BIO": NPc + BIOc, "NP + PET": NPc + PETc,
    "NP + MRI + PET": NPc + MRIc + PETc, "All modalities": SCORE,
}
abl = {}
for g, cs in groups.items():
    pipe = make_pipe(LogisticRegression(max_iter=5000, class_weight=wd, C=1.0,
                                        random_state=RANDOM_STATE), cs)
    s = cross_val_score(pipe, fusion[cs], yB, cv=cv5, scoring="f1_macro", n_jobs=-1)
    abl[g] = (s.mean(), s.std())
    print(f"  {g:18s}: {s.mean():.4f} ± {s.std():.4f}")
pd.DataFrame([{"grup": g, "f1_mean": m, "f1_sd": s} for g, (m, s) in abl.items()]).to_csv(
    os.path.join(OUT_DIR, "final_ablasyon.csv"), index=False)

g_names = list(abl.keys()); f1s = [abl[g][0] for g in g_names]
bar_cols = ["#2196F3" if g == "All modalities" else "#4CAF50" if "+" in g else "#FF9800" for g in g_names]
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(g_names, f1s, color=bar_cols, edgecolor="white", linewidth=0.5)
for bar, v in zip(bars, f1s):
    ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlabel("CV Macro F1", fontsize=11)
ax.set_title("Modality Ablation Study\n(orange = single modality | green = combination | blue = all)",
             fontsize=12, fontweight="bold")
ax.set_xlim([0, max(f1s) * 1.15])
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fusion_05_ablation.png"), dpi=300, bbox_inches="tight")
plt.show()
print("  Kaydedildi: fusion_05_ablation.png")

# ---- Şekil 6–8: SHAP (son model) ----
LBL = {f"{p}_{c.lower()}_score": f"{p}: {c} score"
       for p in ["NP", "MRI", "BIO", "PET"] for c in TARGET_NAMES}
try:
    import shap
    print("\nSHAP hesaplanıyor (son model)...")
    X_t  = final[:-1].transform(X)
    et   = final.named_steps["model"]
    expl = shap.TreeExplainer(et)
    sv   = expl.shap_values(X_t)
    names = [LBL[c] for c in SCORE]
    X_disp = pd.DataFrame(X_t, columns=names)
    sv_c = (lambda i: sv[i]) if isinstance(sv, list) else (lambda i: sv[:, :, i])

    # Şekil 6: arı kovanı
    fig, axes = plt.subplots(2, 2, figsize=(18, 13)); axes = axes.flatten()
    for i, (cls, ax) in enumerate(zip(TARGET_NAMES, axes)):
        plt.sca(ax)
        shap.summary_plot(sv_c(i), X_disp, plot_type="dot", show=False,
                          color_bar=True, max_display=16)
        ax.set_title(f"SHAP — Fusion predicting {cls}", fontsize=12, fontweight="bold")
    fig.suptitle("Fusion Model — SHAP Feature Contributions per Class\n"
                 "(red = feature increases probability of this class, blue = decreases probability)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fusion_06_shap_beeswarm.png"), dpi=300, bbox_inches="tight")
    plt.show()
    print("  Kaydedildi: fusion_06_shap_beeswarm.png")

    # Şekil 7: ortalama |SHAP|
    mean_abs = np.mean([np.abs(sv_c(i)).mean(axis=0) for i in range(4)], axis=0)
    sb = pd.DataFrame({"Feature": names, "MeanSHAP": mean_abs}).sort_values("MeanSHAP")
    print("\nOrtalama |SHAP| (büyükten küçüğe):")
    for _, r in sb[::-1].iterrows():
        print(f"  {r['Feature']:20s} {r['MeanSHAP']:.4f}")
    sb.to_csv(os.path.join(OUT_DIR, "final_shap_ortalama.csv"), index=False)
    mod_col = lambda f: COLORS[["NP", "MRI", "BIO", "PET"].index(f.split(":")[0])]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(sb["Feature"], sb["MeanSHAP"], color=[mod_col(f) for f in sb["Feature"]],
            edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP value| (average impact on model output)", fontsize=11)
    ax.set_title("Fusion Model — Mean Absolute SHAP Values\n"
                 "(blue=NP | green=MRI | orange=BIO | red=PET)", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fusion_07_shap_bar.png"), dpi=300)
    plt.show()
    print("  Kaydedildi: fusion_07_shap_bar.png")

    # Şekil 8: şelale (her sınıftan ilk katılımcı — eski kodla aynı seçim)
    ev = expl.expected_value
    ev = list(ev) if isinstance(ev, (list, np.ndarray)) else [ev] * 4
    fig, axes = plt.subplots(2, 2, figsize=(18, 14)); axes = axes.flatten()
    for i, (cls, ax) in enumerate(zip(TARGET_NAMES, axes)):
        pid = int(np.where(yB == i)[0][0])
        plt.sca(ax)
        shap.waterfall_plot(shap.Explanation(values=sv_c(i)[pid], base_values=float(ev[i]),
                                             data=X_disp.iloc[pid].values, feature_names=names),
                            max_display=12, show=False)
        ax.set_title(f"SHAP Waterfall — Example {cls} Patient", fontsize=11, fontweight="bold")
        print(f"  Şelale örneği {cls}: RID={fusion['RID'].iloc[pid]}")
    fig.suptitle("Fusion Model — SHAP Waterfall Plots\n"
                 "How each modality score contributed to one example prediction per class",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fusion_08_shap_waterfall.png"), dpi=300, bbox_inches="tight")
    plt.show()
    print("  Kaydedildi: fusion_08_shap_waterfall.png")
except ImportError:
    print("\n[UYARI] shap kurulu değil — SHAP şekilleri atlandı.")
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"\n[UYARI] SHAP şekilleri üretilemedi: {e}")

print(f"\nBitti. Çıktılar: {OUT_DIR}")
