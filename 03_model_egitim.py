"""
============================================================
ReadmitAI — Aşama 3: Model Eğitimi ve Karşılaştırma
Dosya: 03_model_egitim.py
============================================================

Bu script ne yapıyor?
----------------------
1. Temiz train/test verisini yükler
2. 3 ML modeli eğitir: Logistic Regression, Random Forest, XGBoost
3. Her model için metrik hesaplar (Accuracy, Precision, Recall, F1, AUC-ROC)
4. Confusion matrix görselleştirir
5. ROC eğrisi karşılaştırır
6. En iyi modeli (XGBoost) kaydeder

ÖĞRENİLECEK KAVRAMLAR:
- Accuracy neden yanlış metrik olabilir (dengesiz veri için)
- Precision vs Recall trade-off (tıbbi bağlamda)
- AUC-ROC: model ayırt etme gücü
- Confusion Matrix yorumu
- GridSearchCV ile hyperparameter tuning
- Cross-validation mantığı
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

import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)
from sklearn.model_selection import GridSearchCV, cross_val_score
import xgboost as xgb

warnings.filterwarnings("ignore")

# ============================================================
# AYARLAR
# ============================================================
PROCESSED_DIR = "data/processed"
MODEL_DIR     = "model"
FIGURES_DIR   = "outputs/figures"
RANDOM_STATE  = 42

COLORS = {
    "primary":   "#4F46E5",
    "secondary": "#10B981",
    "danger":    "#EF4444",
    "warning":   "#F59E0B",
    "lr":        "#8B5CF6",   # Logistic Regression -> mor
    "rf":        "#3B82F6",   # Random Forest -> mavi
    "xgb":       "#F59E0B",   # XGBoost -> sarı
    "bg":        "#F8FAFC",
    "text":      "#1E293B",
}


# ============================================================
# FONKSİYON 1: Veri Yükleme
# ============================================================
def veri_yukle():
    """Train ve test setlerini yükler."""
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path  = os.path.join(PROCESSED_DIR, "test.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError("Train seti bulunamadı. Önce 02_veri_temizleme.py çalıştırın!")

    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)

    X_train = train.drop(columns=["readmitted_binary"])
    y_train = train["readmitted_binary"]
    X_test  = test.drop(columns=["readmitted_binary"])
    y_test  = test["readmitted_binary"]

    print(f"[OK] Train: {X_train.shape[0]:,} × {X_train.shape[1]}")
    print(f"[OK] Test : {X_test.shape[0]:,} × {X_test.shape[1]}")

    return X_train, X_test, y_train, y_test


# ============================================================
# FONKSİYON 2: Metrik Hesaplama
# ============================================================
def metrik_hesapla(model_adi, y_test, y_pred, y_prob) -> dict:
    """
    Sınıflandırma metriklerini hesaplar.

    Neden Accuracy tek başına yeterli değil?
    ----------------------------------------
    %11 pozitif olan verimizde "hepsini 0 de" dersek:
    -> Accuracy = %89  (görünüşte mükemmel!)
    -> Recall   = 0    (hiç pozitif yakalamadık!)

    Tıbbi bağlamda Recall kritik:
    -> "Gerçekten hasta olanların yüzde kaçını bulduk?"
    -> Yanlış Negatif (hasta ama bulmadık) = tehlikeli!

    Precision-Recall dengesi F1 skoru ile ölçülür.
    AUC-ROC ise threshold'dan bağımsız model gücünü gösterir.
    """
    return {
        "Model":     model_adi,
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC-ROC":   round(roc_auc_score(y_test, y_prob), 4),
    }


# ============================================================
# FONKSİYON 3: Logistic Regression (Baseline)
# ============================================================
def logistic_regression_egit(X_train, y_train, X_test, y_test):
    """
    Baseline model: Logistic Regression.

    Neden baseline?
    - Basit, yorumlanabilir, hızlı
    - Karmaşık modeller buna göre değerlendirilir
    - Eğer LR iyi performans gösteriyorsa veri iyi hazırlanmış demektir

    max_iter=1000: Küçük değerlerde convergence uyarısı alabilirsin,
    bu parametre optimizer'ın kaç adım deneyeceğini belirtir.
    """
    print("\n[->] Logistic Regression eğitiliyor...")
    start = time.time()

    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight="balanced",   # Sınıf dengesizliğini ağırlıkla kompanse et
        C=1.0                       # Regularization (L2 ceza terimi)
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    sure = round(time.time() - start, 2)

    metrik = metrik_hesapla("Logistic Regression", y_test, y_pred, y_prob)
    metrik["Süre (s)"] = sure

    print(f"  Tamamlandı ({sure}s)")
    print(f"  AUC-ROC: {metrik['AUC-ROC']}, F1: {metrik['F1']}")

    return model, y_pred, y_prob, metrik


# ============================================================
# FONKSİYON 4: Random Forest
# ============================================================
def random_forest_egit(X_train, y_train, X_test, y_test):
    """
    Random Forest: Ensemble yöntemi.

    Nasıl çalışır?
    - N adet karar ağacı eğitir (n_estimators=200)
    - Her ağaç rastgele bir veri alt kümesi ve özellik alt kümesi kullanır
    - Tahmin: her ağacın oyunu topla (majority vote)

    Neden daha iyi?
    - Tek ağacın overfitting sorununu aşar
    - Doğrusal olmayan ilişkileri öğrenir
    - Özellik önemliliği (feature importance) verir
    """
    print("\n[->] Random Forest eğitiliyor...")
    start = time.time()

    model = RandomForestClassifier(
        n_estimators=200,          # 200 ağaç
        max_depth=12,              # Aşırı büyüme engeli
        min_samples_split=10,      # Dal bölmek için min örnek
        class_weight="balanced",   # Sınıf ağırlıkları
        random_state=RANDOM_STATE,
        n_jobs=-1                  # Tüm CPU çekirdeklerini kullan
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    sure = round(time.time() - start, 2)

    metrik = metrik_hesapla("Random Forest", y_test, y_pred, y_prob)
    metrik["Süre (s)"] = sure

    print(f"  Tamamlandı ({sure}s)")
    print(f"  AUC-ROC: {metrik['AUC-ROC']}, F1: {metrik['F1']}")

    return model, y_pred, y_prob, metrik


# ============================================================
# FONKSİYON 5: XGBoost (Ana Model)
# ============================================================
def xgboost_egit(X_train, y_train, X_test, y_test):
    """
    XGBoost: Gradient Boosting — ana modelimiz.

    Gradient Boosting nedir?
    - Sıralı ağaç öğrenme: Her yeni ağaç, önceki hatayı düzeltir
    - "Gradient" = hata fonksiyonunun türevi yönünde optimize et
    - Boosting = zayıf modelleri birleştirerek güçlü model yap

    Neden XGBoost?
    - Tablo/yapısal veri için genellikle en iyi performans
    - Yerleşik regularization (overfitting önleme)
    - Hız: C++ backend, paralel ağaç büyütme
    - Eksik değer desteği
    - Kaggle yarışmalarının favorisi

    scale_pos_weight: Dengesiz veri için negatif/pozitif oranı
    """
    print("\n[->] XGBoost eğitiliyor...")
    start = time.time()

    # Pozitif/Negatif oranı hesapla (SMOTE sonrası ~1.0 olacak)
    neg_pos_oran = (y_train == 0).sum() / (y_train == 1).sum()

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,             # Her ağaç için veri örnekleme oranı
        colsample_bytree=0.8,      # Her ağaç için özellik örnekleme oranı
        scale_pos_weight=neg_pos_oran,
        use_label_encoder=False,
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0
    )

    # Early stopping ile eğit (validation set kullan)
    from sklearn.model_selection import train_test_split as tts
    X_tr, X_val, y_tr, y_val = tts(
        X_train, y_train, test_size=0.1, random_state=RANDOM_STATE, stratify=y_train
    )

    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    sure = round(time.time() - start, 2)

    metrik = metrik_hesapla("XGBoost", y_test, y_pred, y_prob)
    metrik["Süre (s)"] = sure

    print(f"  Tamamlandı ({sure}s)")
    print(f"  AUC-ROC: {metrik['AUC-ROC']}, F1: {metrik['F1']}")

    return model, y_pred, y_prob, metrik


# ============================================================
# FONKSİYON 6: Görselleştirme
# ============================================================
def gorsellestir(modeller_data, X_test, y_test):
    """
    Confusion matrix ve ROC eğrilerini çizer.

    modeller_data = [
        (model_adi, y_pred, y_prob, metrik, renk),
        ...
    ]
    """
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": COLORS["bg"],
        "axes.facecolor": COLORS["bg"],
    })

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.4, wspace=0.4)

    # --- Satır 1: Confusion Matrisler ---
    for i, (adi, y_pred, y_prob, metrik, renk) in enumerate(modeller_data):
        ax = fig.add_subplot(gs[0, i])
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    ax=ax, cbar=False, linewidths=1,
                    annot_kws={"size": 12, "weight": "bold"})
        ax.set_title(f"{adi}\nAUC={metrik['AUC-ROC']}", fontweight="bold", fontsize=10)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.set_xticklabels(["Düşük(0)", "Yüksek(1)"], fontsize=8)
        ax.set_yticklabels(["Düşük(0)", "Yüksek(1)"], fontsize=8, rotation=0)

    # --- Satır 2 Sol: ROC Eğrisi Karşılaştırma ---
    ax_roc = fig.add_subplot(gs[1, :2])
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Rastgele")

    for adi, y_pred, y_prob, metrik, renk in modeller_data:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, color=renk, linewidth=2.5,
                    label=f"{adi} (AUC={metrik['AUC-ROC']})")

    ax_roc.set_title("ROC Eğrisi Karşılaştırması", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(fontsize=9, loc="lower right")
    ax_roc.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")

    # --- Satır 2 Sağ: Metrik Karşılaştırma ---
    ax_metrik = fig.add_subplot(gs[1, 2:])
    metrik_isimleri = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
    model_isimleri  = [d[0] for d in modeller_data]
    renkler         = [d[4] for d in modeller_data]

    x = np.arange(len(metrik_isimleri))
    genislik = 0.25

    for i, (adi, _, _, metrik, renk) in enumerate(modeller_data):
        degerler = [metrik[m] for m in metrik_isimleri]
        offset = (i - 1) * genislik
        bars = ax_metrik.bar(x + offset, degerler, genislik,
                             label=adi, color=renk, alpha=0.85,
                             edgecolor="white")
        for bar in bars:
            ax_metrik.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=6, color=COLORS["text"]
            )

    ax_metrik.set_xticks(x)
    ax_metrik.set_xticklabels(metrik_isimleri, fontsize=9)
    ax_metrik.set_ylim(0, 1.1)
    ax_metrik.set_title("Model Metrikleri Karşılaştırması", fontweight="bold")
    ax_metrik.legend(fontsize=9)
    ax_metrik.set_ylabel("Skor")

    plt.suptitle("ReadmitAI — Model Eğitimi ve Karşılaştırması",
                 fontsize=14, fontweight="bold", y=1.01, color=COLORS["text"])

    kayit = os.path.join(FIGURES_DIR, "03_model_egitim.png")
    plt.savefig(kayit, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[OK] Grafik kaydedildi: {kayit}")


# ============================================================
# FONKSİYON 7: Özellik Önemi
# ============================================================
def ozellik_onem_gorsellestir(xgb_model, feature_names):
    """XGBoost özellik önem skorlarını görselleştirir."""
    onemler = xgb_model.feature_importances_
    onem_df = pd.DataFrame({
        "Özellik": feature_names,
        "Önem": onemler
    }).sort_values("Önem", ascending=True).tail(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    bars = ax.barh(onem_df["Özellik"], onem_df["Önem"],
                   color=COLORS["xgb"], edgecolor="white", alpha=0.85)

    for bar in bars:
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.4f}", va="center", fontsize=8)

    ax.set_title("XGBoost — En Önemli 20 Özellik", fontweight="bold",
                 fontsize=13, color=COLORS["text"])
    ax.set_xlabel("Önem Skoru (Gain)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    kayit = os.path.join(FIGURES_DIR, "03_feature_importance.png")
    plt.savefig(kayit, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Feature importance kaydedildi: {kayit}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("="*60)
    print("  ReadmitAI — Aşama 3: Model Eğitimi")
    print("="*60)

    # Veri yükle
    X_train, X_test, y_train, y_test = veri_yukle()

    # Feature isimleri
    feature_names = list(X_train.columns)

    # Modelleri eğit
    lr_model, lr_pred, lr_prob, lr_metrik     = logistic_regression_egit(X_train, y_train, X_test, y_test)
    rf_model, rf_pred, rf_prob, rf_metrik     = random_forest_egit(X_train, y_train, X_test, y_test)
    xgb_model, xgb_pred, xgb_prob, xgb_metrik = xgboost_egit(X_train, y_train, X_test, y_test)

    # Metrik tablosu
    print("\n" + "="*60)
    print("  MODEL KARŞILAŞTIRMA TABLOSU")
    print("="*60)
    tablo = pd.DataFrame([lr_metrik, rf_metrik, xgb_metrik])
    print(tablo.to_string(index=False))
    
    # ML metriklerini kaydet (04_derin_ogrenme.py için)
    tablo.to_csv(os.path.join(MODEL_DIR, "ml_metrikler.csv"), index=False)
    print(f"[OK] ML metrikleri kaydedildi: {os.path.join(MODEL_DIR, 'ml_metrikler.csv')}")

    # En iyi model
    en_iyi_idx = tablo["AUC-ROC"].idxmax()
    print(f"\n  BEST En iyi model: {tablo.loc[en_iyi_idx, 'Model']} (AUC={tablo.loc[en_iyi_idx, 'AUC-ROC']})")

    # Görselleştir
    modeller_data = [
        ("LR",          lr_pred,  lr_prob,  lr_metrik,  COLORS["lr"]),
        ("Random Forest", rf_pred,  rf_prob,  rf_metrik,  COLORS["rf"]),
        ("XGBoost",     xgb_pred, xgb_prob, xgb_metrik, COLORS["xgb"]),
    ]
    gorsellestir(modeller_data, X_test, y_test)
    ozellik_onem_gorsellestir(xgb_model, feature_names)

    # XGBoost'u kaydet (backend için)
    model_yolu = os.path.join(MODEL_DIR, "xgboost_readmit.pkl")
    joblib.dump(xgb_model, model_yolu)
    print(f"\n[OK] XGBoost modeli kaydedildi: {model_yolu}")

    # Backend model dizinini oluştur
    backend_yolu = os.path.join("backend", "model", "xgboost_readmit.pkl")
    os.makedirs(os.path.dirname(backend_yolu), exist_ok=True)

    # Backend'e de kopyala
    joblib.dump(xgb_model, backend_yolu)
    print(f"[OK] Backend için kopyalandı: {backend_yolu}")

    # Feature isimlerini de backend'e kopyala
    backend_features = os.path.join("backend", "model", "feature_names.pkl")
    feature_names_loaded = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl")) if os.path.exists(os.path.join(MODEL_DIR, "feature_names.pkl")) else feature_names
    joblib.dump(feature_names, backend_features)
    print(f"[OK] Feature isimleri backend'e kopyalandı: {backend_features}")

    # Classification Report
    print("\n  XGBoost — Detaylı Classification Report:")
    print(classification_report(y_test, xgb_pred, target_names=["Düşük Risk", "Yüksek Risk"]))

    print("\n" + "="*60)
    print("  DONE Aşama 3 tamamlandı!")
    print("  Sıradaki adım: python 04_derin_ogrenme.py")
    print("="*60)


if __name__ == "__main__":
    main()
