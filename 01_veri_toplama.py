"""
============================================================
ReadmitAI — Aşama 1: Veri Toplama ve Keşifsel Analiz
Dosya: 01_veri_toplama.py
============================================================

Bu script ne yapıyor?
----------------------
1. Kaggle API ile diyabet veri setini indirir
2. Veriyi yükler (eksik değerler "?" ile kodlanmış -> NaN'a çevrilir)
3. Keşifsel veri analizi (EDA) yapar
4. 4 temel grafik üretir ve kaydeder
5. Hedef değişkeni ikili sınıfa dönüştürür
6. Ham işlenmiş veriyi kaydeder

ÖĞRENİLECEK KAVRAMLAR:
- na_values parametresi: "?" karakterini NaN'a otomatik çevirmek
- value_counts() ile sınıf dağılımı inceleme
- describe() ile temel istatistikler
- Sınıf dengesizliği problemi (yalnızca %11 pozitif)
- Binary encoding: çok sınıflı hedefi 0/1'e dönüştürme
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

import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# AYARLAR
# ============================================================
DATA_DIR      = "data/raw"
PROCESSED_DIR = "data/processed"
FIGURES_DIR   = "outputs/figures"
KAGGLE_SLUG   = "brandao/diabetes"
CSV_FILENAME  = "diabetic_data.csv"

# Klasörlerin var olduğundan emin ol
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Renk paleti (tüm grafiklerde tutarlı)
COLORS = {
    "primary":   "#4F46E5",   # indigo
    "secondary": "#10B981",   # emerald
    "danger":    "#EF4444",   # red
    "warning":   "#F59E0B",   # amber
    "bg":        "#F8FAFC",
    "text":      "#1E293B",
}

# ============================================================
# FONKSİYON 1: Veri İndirme
# ============================================================
def veri_indir():
    """
    Kaggle CLI kullanarak veri setini indirir.

    Nasıl çalışır?
    - 'kaggle datasets download' komutu Kaggle API ile veriyi çeker
    - '-d brandao/diabetes' -> hangi dataset'i istediğimizi belirtir
    - '-p data/raw' -> nereye indireceğimizi belirtir
    - '--unzip' -> ZIP dosyasını otomatik açar

    Ön koşul: ~/.kaggle/kaggle.json dosyasında API anahtarı olmalı
    Kaggle hesabı -> Settings -> API -> Create New Token
    """
    csv_path = os.path.join(DATA_DIR, CSV_FILENAME)

    if os.path.exists(csv_path):
        print(f"[OK] Veri zaten mevcut: {csv_path}")
        print(f"    Boyut: {os.path.getsize(csv_path) / 1024 / 1024:.1f} MB")
        return csv_path

    print("[->] Kaggle API ile veri indiriliyor...")
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "download",
             "-d", KAGGLE_SLUG,
             "-p", DATA_DIR,
             "--unzip"],
            capture_output=True, text=True, check=True
        )
        print(result.stdout)
        print(f"[OK] İndirme tamamlandı: {csv_path}")
    except subprocess.CalledProcessError as e:
        print(f"[X] Kaggle indirme hatası:\n{e.stderr}")
        print("\nManuel indirme adımları:")
        print("  1. https://www.kaggle.com/datasets/brandao/diabetes adresine git")
        print("  2. 'Download' butonuna tıkla")
        print("  3. ZIP dosyasını data/raw/ klasörüne çıkart")
        raise
    except FileNotFoundError:
        print("[X] 'kaggle' komutu bulunamadı. Kurulum: pip install kaggle")
        raise

    return csv_path


# ============================================================
# FONKSİYON 2: Veri Yükleme
# ============================================================
def veri_yukle(csv_path: str) -> pd.DataFrame:
    """
    CSV dosyasını pandas DataFrame'e yükler.

    KRİTİK: na_values=["?"]
    -------------------------
    Bu veri setinin özel bir özelliği var: eksik değerler
    NaN olarak değil, "?" karakteriyle kodlanmış.
    pandas bunu string olarak okur (yanlış!).

    na_values=["?"] parametresi ile pandas'a şunu söylüyoruz:
    "Bir hücrede '?' görürsen onu NaN (missing) olarak kayıt et"

    Bu olmadan eksik değerler hiç görünmez, analiz hatalı olur!
    """
    print(f"\n[->] Veri yükleniyor: {csv_path}")

    df = pd.read_csv(
        csv_path,
        na_values=["?"],          # ← KRİTİK parametre!
        low_memory=False
    )

    print(f"[OK] Yükleme tamamlandı")
    print(f"    Satır sayısı  : {df.shape[0]:,}")
    print(f"    Sütun sayısı  : {df.shape[1]}")
    print(f"    Bellek kullanımı: {df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")

    return df


# ============================================================
# FONKSİYON 3: Keşifsel Veri Analizi
# ============================================================
def eda_raporu(df: pd.DataFrame):
    """
    Veri setinin temel özelliklerini raporlar.

    İçerik:
    - Sütun türleri ve eksik değer sayısı
    - Hedef değişken dağılımı
    - Sayısal sütunların istatistikleri
    """
    print("\n" + "="*60)
    print("  KEŞIFSEL VERİ ANALİZİ (EDA)")
    print("="*60)

    # --- Genel Bilgi ---
    print("\nSTATS VERİ SETİ GENEL BİLGİSİ")
    print(f"  Toplam kayıt  : {df.shape[0]:,}")
    print(f"  Toplam sütun  : {df.shape[1]}")
    print(f"  Sayısal sütun : {df.select_dtypes(include=np.number).shape[1]}")
    print(f"  Kategorik sütun: {df.select_dtypes(include='object').shape[1]}")

    # --- Eksik Değer Raporu ---
    print("\nSEARCH EKSİK DEĞER RAPORU (İlk 10 sütun)")
    eksik = df.isnull().sum()
    eksik_yuzde = (eksik / len(df) * 100).round(2)
    eksik_tablo = pd.DataFrame({
        "Eksik Adet": eksik,
        "Eksik %": eksik_yuzde
    })
    eksik_tablo = eksik_tablo[eksik_tablo["Eksik Adet"] > 0].sort_values(
        "Eksik Adet", ascending=False
    )
    print(eksik_tablo.to_string())

    # --- Hedef Değişken ---
    print("\nTARGET HEDEF DEĞİŞKEN: readmitted")
    print(df["readmitted"].value_counts())
    print("\nYüzdeler:")
    print(df["readmitted"].value_counts(normalize=True).round(3) * 100)

    # --- Sayısal Sütunlar ---
    print("\nPLOT SAYISAL SÜTUNLAR — İstatistikler")
    sayisal_kolonlar = [
        "time_in_hospital", "num_lab_procedures",
        "num_procedures", "num_medications",
        "number_diagnoses"
    ]
    print(df[sayisal_kolonlar].describe().round(2).to_string())


# ============================================================
# FONKSİYON 4: Grafik Üretme
# ============================================================
def grafik_uret(df: pd.DataFrame):
    """
    4 temel grafik üretir ve outputs/figures/ klasörüne kaydeder.

    Grafikler:
    1. Hedef değişken sınıf dağılımı (bar chart)
    2. Hastanede kalış süresi dağılımı (histogram)
    3. Yaş grubu vs yatış oranı (grouped bar)
    4. İlaç sayısı dağılımı (box plot)
    """
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": COLORS["bg"],
        "axes.facecolor": COLORS["bg"],
    })

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("ReadmitAI — Keşifsel Veri Analizi",
                 fontsize=16, fontweight="bold", color=COLORS["text"], y=1.01)

    # --- Grafik 1: Hedef Dağılımı --------------------------
    ax1 = axes[0, 0]
    sinif_sayilari = df["readmitted"].value_counts()
    renk_listesi = [COLORS["secondary"], COLORS["warning"], COLORS["danger"]]
    bars = ax1.bar(sinif_sayilari.index, sinif_sayilari.values,
                   color=renk_listesi, edgecolor="white", linewidth=1.5)

    for bar, sayi in zip(bars, sinif_sayilari.values):
        yuzde = sayi / len(df) * 100
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 500,
                 f"{sayi:,}\n({yuzde:.1f}%)",
                 ha="center", va="bottom", fontsize=9,
                 color=COLORS["text"])

    ax1.set_title("Hedef Değişken Dağılımı", fontweight="bold")
    ax1.set_xlabel("Yeniden Yatış Durumu")
    ax1.set_ylabel("Hasta Sayısı")
    ax1.set_ylim(0, sinif_sayilari.max() * 1.2)

    # --- Grafik 2: Hastanede Kalış Süresi ------------------
    ax2 = axes[0, 1]
    ax2.hist(df["time_in_hospital"], bins=14,
             color=COLORS["primary"], edgecolor="white",
             linewidth=0.8, alpha=0.85)
    ax2.axvline(df["time_in_hospital"].mean(), color=COLORS["danger"],
                linestyle="--", linewidth=1.8, label=f"Ortalama: {df['time_in_hospital'].mean():.1f} gün")
    ax2.set_title("Hastanede Kalış Süresi Dağılımı", fontweight="bold")
    ax2.set_xlabel("Gün Sayısı")
    ax2.set_ylabel("Hasta Sayısı")
    ax2.legend(fontsize=9)

    # --- Grafik 3: Yaş Grubu vs Yatış Oranı ---------------─
    ax3 = axes[1, 0]
    df_yas = df[["age", "readmitted"]].copy()
    df_yas["erken_yatis"] = (df_yas["readmitted"] == "<30").astype(int)

    yas_sirasi = [
        "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
        "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"
    ]
    yas_oran = df_yas.groupby("age")["erken_yatis"].mean() * 100
    yas_oran = yas_oran.reindex([y for y in yas_sirasi if y in yas_oran.index])

    ax3.bar(range(len(yas_oran)), yas_oran.values,
            color=COLORS["warning"], edgecolor="white", linewidth=1.2)
    ax3.set_xticks(range(len(yas_oran)))
    ax3.set_xticklabels(yas_oran.index, rotation=45, ha="right", fontsize=8)
    ax3.set_title("Yaş Grubuna Göre Erken Yatış Oranı (<30 gün)", fontweight="bold")
    ax3.set_xlabel("Yaş Grubu")
    ax3.set_ylabel("Erken Yatış Oranı (%)")

    # --- Grafik 4: İlaç Sayısı Box Plot --------------------
    ax4 = axes[1, 1]
    gruplar = [
        df[df["readmitted"] == "NO"]["num_medications"].dropna(),
        df[df["readmitted"] == ">30"]["num_medications"].dropna(),
        df[df["readmitted"] == "<30"]["num_medications"].dropna(),
    ]
    bp = ax4.boxplot(gruplar, patch_artist=True,
                     medianprops=dict(color="white", linewidth=2))
    for patch, renk in zip(bp["boxes"],
                           [COLORS["secondary"], COLORS["warning"], COLORS["danger"]]):
        patch.set_facecolor(renk)
        patch.set_alpha(0.8)

    ax4.set_xticks([1, 2, 3])
    ax4.set_xticklabels(["NO\n(Yatış Yok)", ">30 Gün\n(Geç)", "<30 Gün\n(Erken)"])
    ax4.set_title("Yatış Durumuna Göre İlaç Sayısı", fontweight="bold")
    ax4.set_ylabel("İlaç Sayısı")

    patches = [
        mpatches.Patch(color=COLORS["secondary"], label="NO"),
        mpatches.Patch(color=COLORS["warning"], label=">30 gün"),
        mpatches.Patch(color=COLORS["danger"], label="<30 gün"),
    ]
    ax4.legend(handles=patches, fontsize=8, loc="upper right")

    plt.tight_layout()
    kayit_yolu = os.path.join(FIGURES_DIR, "01_eda_grafikleri.png")
    plt.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Grafik kaydedildi: {kayit_yolu}")


# ============================================================
# FONKSİYON 5: Binary Encoding
# ============================================================
def hedef_donustur(df: pd.DataFrame) -> pd.DataFrame:
    """
    3 sınıflı hedef değişkeni 2 sınıflıya dönüştürür.

    Orijinal sınıflar:
    - "NO"  -> Hiç yeniden yatış yok
    - ">30" -> 30 günden sonra yeniden yatış
    - "<30" -> 30 gün içinde yeniden yatış (KRİTİK DURUM!)

    Yeni binary etiket (readmitted_binary):
    - 1 = "<30" (erken yeniden yatış, yüksek risk)
    - 0 = diğerleri (NO veya >30 gün)

    Neden bu şekilde?
    - Klinik açıdan 30 gün içi yatış en kritik olanıdır
    - Hastaneler bu metrikle cezalandırılır (CMS readmission penalties)
    - İkili sınıflandırma problemi daha basit ve yorumlanabilir
    """
    print("\n[->] Hedef değişken dönüştürülüyor...")
    print("  Önce:", df["readmitted"].value_counts().to_dict())

    df = df.copy()
    df["readmitted_binary"] = (df["readmitted"] == "<30").astype(int)

    print("  Sonra (binary):")
    print(f"    0 (Düşük Risk) : {(df['readmitted_binary'] == 0).sum():,}")
    print(f"    1 (Yüksek Risk): {(df['readmitted_binary'] == 1).sum():,}")
    pozitif_oran = df["readmitted_binary"].mean() * 100
    print(f"\n  WARNING  Sınıf dengesizliği: %{pozitif_oran:.1f} pozitif")
    print("     -> Aşama 2'de SMOTE ile dengeleyeceğiz!")

    return df


# ============================================================
# MAIN
# ============================================================
def main():
    print("="*60)
    print("  ReadmitAI — Aşama 1: Veri Toplama")
    print("="*60)

    # Adım 1: İndir
    csv_path = veri_indir()

    # Adım 2: Yükle
    df = veri_yukle(csv_path)

    # Adım 3: EDA Raporu
    eda_raporu(df)

    # Adım 4: Grafik
    grafik_uret(df)

    # Adım 5: Binary Hedef
    df = hedef_donustur(df)

    # Adım 6: Ham işlenmiş veriyi kaydet
    kayit_yolu = os.path.join(PROCESSED_DIR, "ham_islenmis.csv")
    df.to_csv(kayit_yolu, index=False)
    print(f"\n[OK] Ham işlenmiş veri kaydedildi: {kayit_yolu}")
    print(f"    Boyut: {df.shape[0]:,} satır × {df.shape[1]} sütun")

    print("\n" + "="*60)
    print("  DONE Aşama 1 tamamlandı!")
    print("  Sıradaki adım: python 02_veri_temizleme.py")
    print("="*60)


if __name__ == "__main__":
    main()
