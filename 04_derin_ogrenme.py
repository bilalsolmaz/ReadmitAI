"""
============================================================
ReadmitAI — Aşama 4: Derin Öğrenme (PyTorch MLP)
Dosya: 04_derin_ogrenme.py
============================================================

Bu script ne yapıyor?
----------------------
1. PyTorch ile Çok Katmanlı Algılayıcı (MLP) tanımlar
2. Custom Dataset sınıfı yazar
3. BatchNorm + Dropout ile regularization uygular
4. Adam optimizer + BCEWithLogitsLoss ile eğitir
5. Early stopping uygular
6. ML modelleriyle karşılaştırma tablosu üretir
7. Eğitim grafiklerini çizer

ÖĞRENİLECEK KAVRAMLAR:
- MLP Mimarisi: katman, nöron, aktivasyon
- BatchNormalization: eğitimi stabilize etme
- Dropout: overfitting önleme
- BCEWithLogitsLoss: sigmoid + binary cross entropy (sayısal stabilite)
- Early Stopping: val loss iyileşmiyorsa dur
- DataLoader: mini-batch eğitim
- torch.no_grad(): inference modunda gradient hesaplama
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
import warnings
import joblib

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve
)

warnings.filterwarnings("ignore")

# ============================================================
# AYARLAR
# ============================================================
PROCESSED_DIR = "data/processed"
MODEL_DIR     = "model"
FIGURES_DIR   = "outputs/figures"
RANDOM_STATE  = 42

# Hyperparametreler
BATCH_SIZE    = 256
EPOCHS        = 100
LR            = 1e-3          # Learning rate
PATIENCE      = 10            # Early stopping sabırlılığı
HIDDEN_1      = 256
HIDDEN_2      = 128
HIDDEN_3      = 64
DROPOUT_RATE  = 0.3

# GPU varsa GPU, yoksa CPU kullan
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

COLORS = {
    "primary": "#4F46E5",
    "secondary": "#10B981",
    "danger": "#EF4444",
    "mlp": "#EC4899",   # MLP -> pembe
    "bg": "#F8FAFC",
    "text": "#1E293B",
}


# ============================================================
# SINIF 1: Custom Dataset
# ============================================================
class HastaDataset(Dataset):
    """
    PyTorch Dataset sınıfı.

    Neden özel Dataset?
    - DataLoader, veriyi batch'lere böler
    - Her batch için __getitem__ çağrılır
    - Tensor dönüşümü burada yapılır

    __len__: toplam örnek sayısı
    __getitem__: index ile tek örnek döndür (features, label)
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        # float32: PyTorch'un default float tipi
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================
# SINIF 2: MLP Modeli
# ============================================================
class ReadmitMLP(nn.Module):
    """
    Çok Katmanlı Algılayıcı (Multi-Layer Perceptron).

    Mimari:
    Input -> FC(256) -> BN -> ReLU -> Dropout ->
           FC(128) -> BN -> ReLU -> Dropout ->
           FC(64)  -> BN -> ReLU -> Dropout ->
           FC(1)   -> (sigmoid loss içinde)

    BatchNorm (BN) neden?
    - Her katman çıktısını normalize eder
    - Gradient vanishing/exploding sorununu azaltır
    - Daha yüksek learning rate kullanımına izin verir
    - Eğitimi 3-5x hızlandırır

    Dropout neden?
    - Eğitim sırasında nöronların %30'unu rastgele "kapat"
    - Model, tek bir nörona aşırı bağımlı olmamayı öğrenir
    - Regularization: overfitting önleme
    - Inference'da dropout kapalı! (model.eval())

    ReLU neden?
    - f(x) = max(0, x)
    - Gradyan kaybolmasına (vanishing gradient) karşı etkili
    - Hesaplama açısından çok basit
    """
    def __init__(self, input_dim: int):
        super(ReadmitMLP, self).__init__()

        self.network = nn.Sequential(
            # Katman 1
            nn.Linear(input_dim, HIDDEN_1),
            nn.BatchNorm1d(HIDDEN_1),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),

            # Katman 2
            nn.Linear(HIDDEN_1, HIDDEN_2),
            nn.BatchNorm1d(HIDDEN_2),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),

            # Katman 3
            nn.Linear(HIDDEN_2, HIDDEN_3),
            nn.BatchNorm1d(HIDDEN_3),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),

            # Çıkış katmanı (sigmoid yok! Loss içinde var)
            nn.Linear(HIDDEN_3, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


# ============================================================
# FONKSİYON 1: Veri Hazırlama
# ============================================================
def veri_hazirla():
    """
    Train/test verisini yükler ve ölçeklendirir.

    Neden StandardScaler?
    - MLP, gradient descent kullanır
    - Farklı ölçeklerdeki özellikler eğitimi yavaşlatır
    - StandardScaler: (x - mean) / std -> her özellik N(0,1)
    - ÖNEMLİ: scaler'ı yalnızca train'e fit et!
      Test'e transform et (fit değil!)
    """
    train = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    test  = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))

    X_train = train.drop(columns=["readmitted_binary"]).values
    y_train = train["readmitted_binary"].values
    X_test  = test.drop(columns=["readmitted_binary"]).values
    y_test  = test["readmitted_binary"].values

    # Ölçeklendirme (yalnızca train'e fit!)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Scaler'ı kaydet (inference'da gerekecek)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print(f"[OK] Scaler kaydedildi")

    print(f"[OK] Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"    Device: {DEVICE}")

    return X_train, X_test, y_train, y_test


# ============================================================
# FONKSİYON 2: Eğitim Döngüsü
# ============================================================
def egit(model, train_loader, val_loader, optimizer, criterion):
    """
    Early stopping ile tam eğitim döngüsü.

    Early Stopping nedir?
    - Her epoch'ta validation loss hesapla
    - Eğer 'patience' kadar epoch boyunca iyileşme yoksa dur
    - Bu noktada model overfitting yapmadan önce durdu
    - En iyi model ağırlıklarını geri yükle
    """
    train_losses, val_losses = [], []
    en_iyi_val_loss = float("inf")
    sabir_sayaci = 0
    en_iyi_model_weights = None

    print(f"\n[->] MLP eğitimi başlıyor (Device: {DEVICE})")
    print(f"    Mimari: Input -> {HIDDEN_1} -> {HIDDEN_2} -> {HIDDEN_3} -> 1")
    print(f"    Epochs: {EPOCHS}, Batch: {BATCH_SIZE}, LR: {LR}")
    print(f"    Early Stopping Patience: {PATIENCE}\n")

    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        # -- Eğitim modu --------------------------------------
        model.train()   # Dropout aktif, BN train modunda
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()          # Gradyanları sıfırla
            tahmin = model(X_batch)        # Forward pass
            kayip = criterion(tahmin, y_batch)  # Loss hesapla
            kayip.backward()               # Backpropagation
            optimizer.step()              # Ağırlıkları güncelle

            train_loss += kayip.item() * len(y_batch)

        train_loss /= len(train_loader.dataset)

        # -- Validasyon modu ---------------------------------─
        model.eval()    # Dropout kapalı, BN eval modunda
        val_loss = 0.0
        with torch.no_grad():   # Gradient hesaplama (bellek tasarrufu)
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)
                tahmin = model(X_batch)
                kayip = criterion(tahmin, y_batch)
                val_loss += kayip.item() * len(y_batch)

        val_loss /= len(val_loader.dataset)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Her 10 epoch'ta log
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f}")

        # Early Stopping Kontrolü
        if val_loss < en_iyi_val_loss - 1e-4:
            en_iyi_val_loss = val_loss
            sabir_sayaci = 0
            # En iyi ağırlıkları sakla
            en_iyi_model_weights = {
                k: v.clone() for k, v in model.state_dict().items()
            }
        else:
            sabir_sayaci += 1
            if sabir_sayaci >= PATIENCE:
                print(f"\n  STOP Early stopping: {epoch}. epoch'ta duruldu")
                break

    # En iyi ağırlıkları geri yükle
    if en_iyi_model_weights:
        model.load_state_dict(en_iyi_model_weights)

    sure = round(time.time() - start, 1)
    print(f"\n[OK] Eğitim tamamlandı ({sure}s)")

    return train_losses, val_losses


# ============================================================
# FONKSİYON 3: Değerlendirme
# ============================================================
def degerlendir(model, X_test, y_test):
    """
    Test seti üzerinde model performansını değerlendirir.

    Sigmoid neden?
    - Model çıktısı raw logit (−∞ ile +∞ arası)
    - sigmoid(logit) -> [0, 1] olasılık
    - threshold 0.5: >= 0.5 -> pozitif sınıf
    """
    model.eval()
    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        logitler = model(X_tensor)
        olasılıklar = torch.sigmoid(logitler).cpu().numpy()

    y_pred = (olasılıklar >= 0.5).astype(int)

    metrik = {
        "Model":     "MLP (PyTorch)",
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC-ROC":   round(roc_auc_score(y_test, olasılıklar), 4),
    }

    return y_pred, olasılıklar, metrik


# ============================================================
# FONKSİYON 4: Görselleştirme
# ============================================================
def gorsellestir(train_losses, val_losses, y_test, y_pred, y_prob, ml_metrikler):
    """Eğitim eğrisi ve model karşılaştırması."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(COLORS["bg"])

    # -- Eğitim Eğrisi ---------------------------------------─
    ax1 = axes[0]
    ax1.set_facecolor(COLORS["bg"])
    ax1.plot(train_losses, color=COLORS["primary"], label="Train Loss", linewidth=2)
    ax1.plot(val_losses, color=COLORS["danger"], label="Val Loss",
             linewidth=2, linestyle="--")
    ax1.set_title("MLP Eğitim Eğrisi", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # -- Model Karşılaştırma ---------------------------------─
    ax2 = axes[1]
    ax2.set_facecolor(COLORS["bg"])

    tum_metrikler = ml_metrikler  # ML modellerinden gelecek
    metrik_isimleri = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
    x = np.arange(len(metrik_isimleri))
    renk_listesi = [COLORS["primary"], COLORS["secondary"], "#F59E0B", COLORS["mlp"]]

    for i, m in enumerate(tum_metrikler):
        degerler = [m[met] for met in metrik_isimleri]
        offset = (i - len(tum_metrikler)/2 + 0.5) * 0.2
        ax2.bar(x + offset, degerler, 0.18,
                label=m["Model"], color=renk_listesi[i % len(renk_listesi)],
                alpha=0.85, edgecolor="white")

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrik_isimleri, fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_title("Tüm Modeller Karşılaştırması", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.set_ylabel("Skor")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.suptitle("ReadmitAI — Derin Öğrenme (PyTorch MLP)",
                 fontsize=13, fontweight="bold", color=COLORS["text"])
    plt.tight_layout()

    kayit = os.path.join(FIGURES_DIR, "04_derin_ogrenme.png")
    plt.savefig(kayit, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Grafik kaydedildi: {kayit}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("="*60)
    print("  ReadmitAI — Aşama 4: Derin Öğrenme (PyTorch MLP)")
    print("="*60)

    # Veri hazırla
    X_train, X_test, y_train, y_test = veri_hazirla()

    # Dataset ve DataLoader
    # Val için train'in %10'unu ayır (Early Stopping için)
    val_boyut = int(len(X_train) * 0.1)
    X_tr, X_val = X_train[val_boyut:], X_train[:val_boyut]
    y_tr, y_val = y_train[val_boyut:], y_train[:val_boyut]

    train_loader = DataLoader(
        HastaDataset(X_tr, y_tr),
        batch_size=BATCH_SIZE,
        shuffle=True           # Her epoch'ta karıştır
    )
    val_loader = DataLoader(
        HastaDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Model oluştur
    input_dim = X_train.shape[1]
    model = ReadmitMLP(input_dim).to(DEVICE)
    print(f"\n[OK] Model oluşturuldu")
    print(f"    Parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer ve Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    # BCEWithLogitsLoss = sigmoid + binary cross entropy
    # Sayısal olarak sigmoid'i ayrı uygulamaktan daha stabil

    # Eğit
    train_losses, val_losses = egit(model, train_loader, val_loader, optimizer, criterion)

    # Değerlendir
    y_pred, y_prob, mlp_metrik = degerlendir(model, X_test, y_test)
    print(f"\n  MLP Metrikleri:")
    for k, v in mlp_metrik.items():
        if k != "Model":
            print(f"    {k}: {v}")

    # ML modellerinin metriklerini yükle (karşılaştırma için)
    try:
        ml_tablo = pd.read_csv(os.path.join(MODEL_DIR, "ml_metrikler.csv"))
        ml_metrikler_listesi = ml_tablo.to_dict("records")
    except FileNotFoundError:
        # ML sonuçları yoksa dummy değerler
        ml_metrikler_listesi = []

    tum_metrikler = ml_metrikler_listesi + [mlp_metrik]

    # Görselleştir
    gorsellestir(train_losses, val_losses, y_test, y_pred, y_prob, tum_metrikler)

    # Modeli kaydet
    model_kayit = os.path.join(MODEL_DIR, "mlp_readmit.pt")
    torch.save(model.state_dict(), model_kayit)
    print(f"\n[OK] MLP modeli kaydedildi: {model_kayit}")

    # Karşılaştırma tablosunu CSV'e kaydet
    karsilastirma_df = pd.DataFrame(tum_metrikler)
    karsilastirma_df.to_csv(os.path.join(MODEL_DIR, "tum_metrikler.csv"), index=False)
    print(f"[OK] Tüm metrikler kaydedildi: {MODEL_DIR}/tum_metrikler.csv")

    print("\n" + "="*60)
    print("  DONE Aşama 4 tamamlandı!")
    print("  Sıradaki adım: python 05_model_karsilastirma.py")
    print("="*60)


if __name__ == "__main__":
    main()
