"""
============================================================
ReadmitAI — Aşama 5: Model Karşılaştırma ve SHAP Analizi
Dosya: 05_model_karsilastirma.py
============================================================

Bu script ne yapıyor?
----------------------
1. Tüm modellerin metriklerini yan yana karşılaştırır
2. XGBoost için gerçek SHAP değerleri hesaplar
3. SHAP summary plot ve feature importance üretir
4. Partial Dependence Plot (PDP) gösterir
5. Jüri sunumuna hazır final grafikleri üretir

ÖĞRENİLECEK KAVRAMLAR:
- SHAP (SHapley Additive exPlanations) nedir?
- TreeExplainer vs DeepExplainer
- Küresel (global) vs yerel (local) model açıklanabilirliği
- Partial Dependence: tek özelliğin etkisi
- Model yorumlanabilirliği neden önemli (klinik bağlam)
============================================================
"""

import os
import os
import sys

# Çalışma dizinini otomatik olarak script'in olduğu klasör yap (CWD bağımsızlığı için)
try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except Exception:
    pass

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
import joblib
import shap

warnings.filterwarnings("ignore")
shap.initjs()  # JavaScript görsel için (notebook'ta kullanılırsa)

# ============================================================
# AYARLAR
# ============================================================
PROCESSED_DIR = "data/processed"
MODEL_DIR     = "model"
FIGURES_DIR   = "outputs/figures"

COLORS = {
    "primary":   "#4F46E5",
    "secondary": "#10B981",
    "danger":    "#EF4444",
    "warning":   "#F59E0B",
    "lr":        "#8B5CF6",
    "rf":        "#3B82F6",
    "xgb":       "#F59E0B",
    "mlp":       "#EC4899",
    "bg":        "#F8FAFC",
    "text":      "#1E293B",
}


# ============================================================
# FONKSİYON 1: Veri ve Model Yükleme
# ============================================================
def yukle():
    """Test verisi ve XGBoost modelini yükler."""
    test = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    X_test = test.drop(columns=["readmitted_binary"])
    y_test = test["readmitted_binary"]

    model_yolu = os.path.join(MODEL_DIR, "xgboost_readmit.pkl")
    if not os.path.exists(model_yolu):
        raise FileNotFoundError("XGBoost modeli bulunamadı. Önce 03_model_egitim.py çalıştırın!")

    model = joblib.load(model_yolu)
    print(f"[OK] Model yüklendi: {model_yolu}")
    print(f"[OK] Test seti: {X_test.shape[0]:,} örnek")

    return model, X_test, y_test


# ============================================================
# FONKSİYON 2: SHAP Analizi
# ============================================================
def shap_analizi(model, X_test, feature_names):
    """
    SHAP değerlerini hesaplar ve görselleştirir.

    SHAP (SHapley Additive exPlanations) nedir?
    -------------------------------------------
    Oyun teorisinden (Shapley değeri) ilham alan bir yöntem.

    Ana fikir:
    - Her özellik, bir "oyuncu"dur
    - Model tahmin değeri, oyuncuların "koalisyon katkısı"dır
    - SHAP, her özelliğin tahmindeki katkısını adil şekilde ölçer

    Nasıl yorumlanır?
    - SHAP > 0: Bu özellik tahmini ARTTIRIYOR (risk↑)
    - SHAP < 0: Bu özellik tahmini AZALTIYOR (risk↓)
    - |SHAP|: katkının büyüklüğü

    TreeExplainer neden?
    - Tree-based modeller için özel optimize edilmiş
    - Polinom yerine ağaç yapısını kullanarak O(TLD) hesaplama
    - Normal SHAP'ten çok daha hızlı
    """
    print("\n[->] SHAP değerleri hesaplanıyor...")

    # Yalnızca 1000 örnek kullan (hız için)
    sample_size = min(1000, len(X_test))
    X_sample = X_test.sample(sample_size, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    print(f"[OK] SHAP hesaplandı ({sample_size} örnek üzerinde)")

    # -- Grafik 1: Summary Plot (Beeswarm) --------------------
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(COLORS["bg"])

    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        show=False,
        plot_type="dot",   # "dot" = beeswarm, "bar" = bar chart
        max_display=20
    )
    ax = plt.gca()
    ax.set_facecolor(COLORS["bg"])
    plt.title("SHAP Değerleri — Özellik Etki Analizi (Beeswarm)",
              fontsize=13, fontweight="bold", pad=15)

    kayit1 = os.path.join(FIGURES_DIR, "05_shap_beeswarm.png")
    plt.savefig(kayit1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] SHAP beeswarm kaydedildi: {kayit1}")

    # -- Grafik 2: SHAP Bar Chart (Küresel Önem) --------------
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(COLORS["bg"])

    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        show=False,
        plot_type="bar",
        max_display=20
    )
    plt.title("SHAP — Küresel Özellik Önemi (Ortalama |SHAP|)",
              fontsize=13, fontweight="bold", pad=15)

    kayit2 = os.path.join(FIGURES_DIR, "05_shap_bar.png")
    plt.savefig(kayit2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] SHAP bar kaydedildi: {kayit2}")

    # -- Grafik 3: Tek Hasta Analizi (Waterfall) --------------
    try:
        explanation = explainer(X_sample.iloc[:1])
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor(COLORS["bg"])
        shap.plots.waterfall(explanation[0], show=False, max_display=15)
        plt.title("Tek Hasta Tahmini Açıklaması (Waterfall)",
                  fontsize=12, fontweight="bold")
        kayit3 = os.path.join(FIGURES_DIR, "05_shap_waterfall.png")
        plt.savefig(kayit3, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[OK] SHAP waterfall kaydedildi: {kayit3}")
    except Exception as e:
        print(f"  [!] Waterfall atlandı: {e}")

    return shap_values, X_sample


# ============================================================
# FONKSİYON 3: Final Karşılaştırma Tablosu
# ============================================================
def karsilastirma_grafigi():
    """
    Tüm modellerin metriklerini tek bir görselde karşılaştırır.
    Jüri sunumuna hazır profesyonel grafik.
    """
    metrik_dosya = os.path.join(MODEL_DIR, "tum_metrikler.csv")
    if not os.path.exists(metrik_dosya):
        print("[!] Metrik dosyası bulunamadı, bu adım atlanıyor.")
        return

    df = pd.read_csv(metrik_dosya)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(COLORS["bg"])

    metrikler = ["AUC-ROC", "F1", "Recall", "Precision", "Accuracy"]
    renkler = [COLORS["lr"], COLORS["rf"], COLORS["xgb"], COLORS["mlp"]]

    # -- Radar/Bar karşılaştırma ------------------------------─
    ax1 = axes[0]
    ax1.set_facecolor(COLORS["bg"])
    x = np.arange(len(metrikler))
    genislik = 0.2

    for i, row in df.iterrows():
        degerler = [row.get(m, 0) for m in metrikler]
        offset = (i - len(df)/2 + 0.5) * genislik
        bars = ax1.bar(x + offset, degerler, genislik,
                       label=row["Model"],
                       color=renkler[i % len(renkler)],
                       alpha=0.85, edgecolor="white")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrikler, fontsize=10)
    ax1.set_ylim(0, 1.1)
    ax1.set_title("Tüm Modeller — Metrik Karşılaştırması",
                  fontweight="bold", fontsize=12)
    ax1.legend(fontsize=9, loc="lower right")
    ax1.set_ylabel("Skor")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # -- AUC-ROC Sıralama ------------------------------------─
    ax2 = axes[1]
    ax2.set_facecolor(COLORS["bg"])
    df_sorted = df.sort_values("AUC-ROC")

    renk_map = {
        row["Model"]: renkler[i % len(renkler)]
        for i, row in df.iterrows()
    }

    bars = ax2.barh(
        df_sorted["Model"],
        df_sorted["AUC-ROC"],
        color=[renk_map.get(m, COLORS["primary"]) for m in df_sorted["Model"]],
        edgecolor="white",
        alpha=0.85
    )

    for bar in bars:
        ax2.text(bar.get_width() - 0.02, bar.get_y() + bar.get_height()/2,
                 f"{bar.get_width():.4f}",
                 va="center", ha="right", fontsize=10,
                 fontweight="bold", color="white")

    ax2.set_xlim(0.5, 1.0)
    ax2.set_title("AUC-ROC Karşılaştırması (Yüksek = İyi)",
                  fontweight="bold", fontsize=12)
    ax2.set_xlabel("AUC-ROC Skoru")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.suptitle("ReadmitAI — Final Model Karşılaştırması",
                 fontsize=14, fontweight="bold", color=COLORS["text"], y=1.01)
    plt.tight_layout()

    kayit = os.path.join(FIGURES_DIR, "05_final_karsilastirma.png")
    plt.savefig(kayit, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Final karşılaştırma kaydedildi: {kayit}")


# ============================================================
# FONKSİYON 4: Sunum Özet Raporu
# ============================================================
def ozet_raporu(model, X_test, y_test):
    """
    Jüri sunumuna hazır özet metrikleri yazdırır.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, confusion_matrix
    )

    print("\n" + "="*60)
    print("  TARGET JÜRİ SUNUM ÖZETİ — XGBoost (Ana Model)")
    print("="*60)
    print(f"\n  Test Seti: {len(y_test):,} hasta kaydı")
    print(f"  Pozitif (Yüksek Risk): {y_test.sum():,} ({y_test.mean()*100:.1f}%)")
    print(f"\n  STATS Performans Metrikleri:")
    print(f"     Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"     Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"     Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"     F1 Skoru  : {f1_score(y_test, y_pred):.4f}")
    print(f"     AUC-ROC   : {roc_auc_score(y_test, y_prob):.4f}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  STATS Confusion Matrix:")
    print(f"     Gerçek Negatif (TN): {cm[0,0]:,}  -> Doğru Düşük Risk")
    print(f"     Yanlış Pozitif (FP): {cm[0,1]:,}  -> Hatalı Alarm")
    print(f"     Yanlış Negatif (FN): {cm[1,0]:,}  -> Kaçırılan Riskli Hasta")
    print(f"     Gerçek Pozitif (TP): {cm[1,1]:,}  -> Doğru Yüksek Risk")


# ============================================================
# MAIN
# ============================================================
def main():
    print("="*60)
    print("  ReadmitAI — Aşama 5: SHAP ve Final Karşılaştırma")
    print("="*60)

    # Yükle
    model, X_test, y_test = yukle()
    feature_names = list(X_test.columns)

    # SHAP Analizi
    shap_values, X_sample = shap_analizi(model, X_test, feature_names)

    # Final Karşılaştırma Grafiği
    karsilastirma_grafigi()

    # Özet Rapor
    ozet_raporu(model, X_test, y_test)

    print("\n" + "="*60)
    print("  DONE Aşama 5 tamamlandı!")
    print("  Sıradaki adımlar:")
    print("  -> Backend başlat: cd backend && uvicorn main:app --reload")
    print("  -> Frontend başlat: cd frontend && npm run dev")
    print("="*60)


if __name__ == "__main__":
    main()
