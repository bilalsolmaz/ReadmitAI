"""
============================================================
ReadmitAI — Aşama 2: Veri Temizleme ve Ön İşleme
Dosya: 02_veri_temizleme.py
============================================================

Bu script ne yapıyor?
----------------------
1. Ham veriyi yükler
2. Gereksiz/yüksek eksik değerli sütunları siler
3. Kategorik sütunları sayısal değerlere çevirir (encoding)
4. ICD-9 teşhis kodlarını gruplara map eder
5. Outlier tespiti yapar
6. Train/test split (stratified)
7. Yalnızca train setine SMOTE uygular
8. Temiz veriyi kaydeder

ÖĞRENİLECEK KAVRAMLAR:
- Ordinal Encoding: sıralı kategorik veriler (yaş grupları)
- One-Hot vs Label Encoding ne zaman kullanılır
- ICD-9 kod gruplama: tıbbi alan bilgisi gerektiren feature engineering
- SMOTE nedir ve neden yalnızca train'e uygulanır
- Data Leakage: test setine preprocessing sızdırmanın tehlikesi
- Stratified split: sınıf oranlarını koruyarak bölme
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

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib

warnings.filterwarnings("ignore")

# ============================================================
# AYARLAR
# ============================================================
PROCESSED_DIR = "data/processed"
FIGURES_DIR   = "outputs/figures"
MODEL_DIR     = "model"
RANDOM_STATE  = 42

os.makedirs(MODEL_DIR, exist_ok=True)

COLORS = {
    "primary": "#4F46E5",
    "secondary": "#10B981",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "bg": "#F8FAFC",
    "text": "#1E293B",
}

# ============================================================
# SABİTLER — Encoding Haritaları
# ============================================================

# Yaş grubu -> ordinal sayı (sıralı!)
YAS_ENCODING = {
    "[0-10)": 0, "[10-20)": 1, "[20-30)": 2, "[30-40)": 3,
    "[40-50)": 4, "[50-60)": 5, "[60-70)": 6, "[70-80)": 7,
    "[80-90)": 8, "[90-100)": 9,
}

# İlaç değerleri -> ordinal sayı (doz değişim yönü anlamlı)
ILAC_ENCODING = {
    "No": 0,      # ilaç yok / kullanılmıyor
    "Steady": 1,  # doz sabit
    "Up": 2,      # doz artırıldı
    "Down": 3,    # doz azaltıldı
}

# İlaç sütunları (23 adet)
ILAC_SUTUNLARI = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

# Silinecek sütunlar
SILINECEK_SUTUNLAR = [
    "encounter_id",       # kimlik, anlamsız
    "patient_nbr",        # kimlik, anlamsız
    "weight",             # %97 eksik
    "payer_code",         # %40 eksik, klinik önemi az
    "medical_specialty",  # %49 eksik
    "readmitted",         # ham hedef (binary versiyonunu kullanacağız)
]


# ============================================================
# FONKSİYON 1: Veri Yükleme
# ============================================================
def veri_yukle() -> pd.DataFrame:
    """Ham işlenmiş veriyi yükler."""
    yol = os.path.join(PROCESSED_DIR, "ham_islenmis.csv")
    if not os.path.exists(yol):
        raise FileNotFoundError(
            f"[X] '{yol}' bulunamadı. Önce 01_veri_toplama.py çalıştırın!"
        )
    df = pd.read_csv(yol, low_memory=False)
    print(f"[OK] Veri yüklendi: {df.shape[0]:,} satır × {df.shape[1]} sütun")
    return df


# ============================================================
# FONKSİYON 2: Sütun Temizleme
# ============================================================
def sutun_temizle(df: pd.DataFrame) -> pd.DataFrame:
    """
    Gereksiz ve çok eksik sütunları siler.

    Neden bu sütunlar?
    - encounter_id / patient_nbr: Sadece kimlik numarası, model için anlamsız
    - weight: %97 eksik -> doldurmak imkansız, silmek daha sağlıklı
    - payer_code: Sigorta kodu, %40 eksik + klinik önemi düşük
    - medical_specialty: %49 eksik + çok fazla kategori (>70 unique)
    """
    print("\n[->] Gereksiz sütunlar siliniyor...")

    mevcut_silinecek = [s for s in SILINECEK_SUTUNLAR if s in df.columns]
    df = df.drop(columns=mevcut_silinecek)

    print(f"  Silinen sütun sayısı: {len(mevcut_silinecek)}")
    print(f"  Silinen sütunlar: {mevcut_silinecek}")
    print(f"  Kalan sütun sayısı: {df.shape[1]}")

    return df


# ============================================================
# FONKSİYON 3: ICD-9 Teşhis Kodu Gruplama
# ============================================================
def icd9_grupla(kod: str) -> str:
    """
    ICD-9 teşhis kodunu 9 klinik kategoriden birine map eder.

    ICD-9 nedir?
    International Classification of Diseases, 9th Revision.
    Her hastalığın bir numarası var (örn: 250.01 = Diyabet).
    Bu veri setinde diag_1, diag_2, diag_3 sütunları ICD-9 kodu içeriyor.

    Problem: 15.000+ farklı kod var -> model için çok yüksek kardinalite
    Çözüm: Kodu anatomik sisteme göre 9 gruba indir

    Not: 'V' ve 'E' ile başlayanlar özel ICD-9 kodları
    """
    if pd.isna(kod) or str(kod).strip() == "":
        return "Diger"

    kod_str = str(kod).strip()

    # V kodları (V01-V91) veya E kodları (E800-E999) -> Diger
    if kod_str.startswith(("V", "E")):
        return "Diger"

    try:
        # Sayısal kısmı al (250.01 -> 250.01)
        sayi = float(kod_str.split(".")[0])
    except ValueError:
        return "Diger"

    # ICD-9 aralıklarına göre gruplama
    if 390 <= sayi <= 459 or sayi == 785:
        return "Dolasim"
    elif 460 <= sayi <= 519 or sayi == 786:
        return "Solunum"
    elif 520 <= sayi <= 579 or sayi == 787:
        return "Sindirim"
    elif str(kod_str).startswith("250"):
        return "Diyabet"
    elif 800 <= sayi <= 999:
        return "Yaralanma"
    elif 710 <= sayi <= 739:
        return "KasIskelet"
    elif 580 <= sayi <= 629 or sayi == 788:
        return "GenitourinerSistem"
    elif 140 <= sayi <= 239:
        return "Neoplazm"
    else:
        return "Diger"


def teshis_grupla(df: pd.DataFrame) -> pd.DataFrame:
    """
    diag_1, diag_2, diag_3 sütunlarını ICD-9 gruplarına çevirir,
    sonra Label Encoding uygular.

    diag_1 = Ana teşhis (en önemli)
    diag_2 = İkincil teşhis
    diag_3 = Üçüncül teşhis
    """
    print("\n[->] ICD-9 teşhis kodları gruplanıyor...")

    teshis_sutunlari = ["diag_1", "diag_2", "diag_3"]
    mevcut = [s for s in teshis_sutunlari if s in df.columns]

    for sutun in mevcut:
        df[sutun] = df[sutun].apply(icd9_grupla)
        # String kategorileri sayıya çevir (Label Encoding)
        kategoriler = sorted(df[sutun].unique())
        kategori_map = {k: i for i, k in enumerate(kategoriler)}
        df[sutun] = df[sutun].map(kategori_map)
        print(f"  {sutun}: {len(kategoriler)} kategori -> sayısal")

    return df


# ============================================================
# FONKSİYON 4: Kategorik Encoding
# ============================================================
def kategorik_encode(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tüm kategorik sütunları sayısala dönüştürür.

    Yöntemler:
    1. Ordinal Encoding (yaş): "[0-10)" -> 0, "[10-20)" -> 1, ...
       -> Sıralama anlamlı olduğunda kullanılır

    2. Binary Encoding (gender): "Male" -> 1, "Female" -> 0
       -> 2 kategorili değişkenler için

    3. Label Encoding (race, change, diabetesMed):
       -> Kategorileri 0,1,2... olarak kodla

    4. Custom Ordinal (ilaçlar): "No"->0, "Steady"->1, "Up"->2, "Down"->3
       -> Doz değişimi yönü önemli (sıralama mantıklı)
    """
    print("\n[->] Kategorik sütunlar encode ediliyor...")

    # 1. Yaş Encoding
    if "age" in df.columns:
        df["age"] = df["age"].map(YAS_ENCODING)
        print("  [OK] age: ordinal encoding")

    # 2. Gender Binary Encoding
    if "gender" in df.columns:
        df["gender"] = df["gender"].map({"Male": 1, "Female": 0, "Unknown/Invalid": -1})
        print("  [OK] gender: binary encoding")

    # 3. Race Label Encoding
    if "race" in df.columns:
        race_map = {r: i for i, r in enumerate(df["race"].dropna().unique())}
        df["race"] = df["race"].map(race_map).fillna(-1).astype(int)
        print("  [OK] race: label encoding")

    # 4. change ve diabetesMed (Yes/No -> 1/0)
    for sutun in ["change", "diabetesMed"]:
        if sutun in df.columns:
            df[sutun] = df[sutun].map({"Ch": 1, "No": 0, "Yes": 1}).fillna(0).astype(int)
            print(f"  [OK] {sutun}: binary encoding")

    # 5. İlaç Sütunları (23 adet)
    ilac_mevcut = [s for s in ILAC_SUTUNLARI if s in df.columns]
    for sutun in ilac_mevcut:
        df[sutun] = df[sutun].map(ILAC_ENCODING).fillna(0).astype(int)
    print(f"  [OK] {len(ilac_mevcut)} ilaç sütunu: ordinal encoding")

    # 6. A1Cresult, max_glu_serum
    for sutun in ["A1Cresult", "max_glu_serum"]:
        if sutun in df.columns:
            mapping = {"None": 0, "Norm": 1, ">7": 2, ">8": 2, ">200": 2, ">300": 3}
            df[sutun] = df[sutun].map(mapping).fillna(0).astype(int)
            print(f"  [OK] {sutun}: ordinal encoding")

    return df


# ============================================================
# FONKSİYON 5: Eksik Değer Doldurma
# ============================================================
def eksik_doldur(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kalan eksik değerleri doldurur.

    Strateji:
    - Sayısal sütunlar -> medyan (ortanca) ile doldur
      (ortalama yerine medyan: aykırı değerlere daha dayanıklı)
    - Kategorik sütunlar -> mod (en sık değer) ile doldur
    """
    print("\n[->] Kalan eksik değerler dolduruluyor...")

    onceki = df.isnull().sum().sum()

    sayisal = df.select_dtypes(include=np.number).columns
    for col in sayisal:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    kategorik = df.select_dtypes(include="object").columns
    for col in kategorik:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    sonraki = df.isnull().sum().sum()
    print(f"  Önceki eksik: {onceki:,}")
    print(f"  Sonraki eksik: {sonraki}")

    return df


# ============================================================
# FONKSİYON 6: Outlier Tespiti
# ============================================================
def outlier_analiz(df: pd.DataFrame):
    """
    IQR yöntemi ile aykırı değerleri tespit eder ve raporlar.

    IQR (Interquartile Range) nedir?
    - Q1 = %25'lik dilim
    - Q3 = %75'lik dilim
    - IQR = Q3 - Q1
    - Alt sınır = Q1 - 1.5 * IQR
    - Üst sınır = Q3 + 1.5 * IQR
    - Bu sınırların dışındaki değerler = aykırı değer

    Bu veri setinde outlier silmiyoruz (tıbbi veri, aykırı değerler
    gerçek ve klinik olarak anlamlı olabilir). Sadece raporluyoruz.
    """
    print("\n[->] Outlier analizi (IQR yöntemi)...")

    sayisal_kolonlar = [
        "time_in_hospital", "num_lab_procedures",
        "num_procedures", "num_medications", "number_diagnoses"
    ]
    mevcut = [s for s in sayisal_kolonlar if s in df.columns]

    for col in mevcut:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        alt = Q1 - 1.5 * IQR
        ust = Q3 + 1.5 * IQR
        outlier_sayisi = ((df[col] < alt) | (df[col] > ust)).sum()
        oran = outlier_sayisi / len(df) * 100
        print(f"  {col:<25} -> {outlier_sayisi:,} outlier ({oran:.1f}%)")

    print("  INFO  Tıbbi veri olduğundan outlier'lar silinmiyor")


# ============================================================
# FONKSİYON 7: Train/Test Split + SMOTE
# ============================================================
def veri_bol_ve_dengele(df: pd.DataFrame):
    """
    Veriyi eğitim/test olarak böler ve eğitim setine SMOTE uygular.

    KRİTİK KURAL: SMOTE yalnızca TRAIN setine!
    -------------------------------------------
    Yanlış yaklaşım: Tüm veriye SMOTE uygula, sonra böl
    -> Data Leakage! Test seti yapay örnekler içerir
    -> Gerçek dünya performansı tahmin edilemez

    Doğru yaklaşım:
    1. Önce böl (train/test)
    2. Sadece train'e SMOTE uygula
    3. Test seti ham ve doğal kalır

    SMOTE (Synthetic Minority Oversampling Technique) nedir?
    - Azınlık sınıfı (yüksek risk = 1) örnekleri alır
    - Komşu örnekler arasında yapay ara noktalar üretir
    - Böylece 11%:89% -> 50%:50% dengesi sağlanır
    """
    print("\n[->] Train/Test split yapılıyor...")

    # Hedef değişkeni ayır
    X = df.drop(columns=["readmitted_binary"])
    y = df["readmitted_binary"]

    # Yalnızca sayısal sütunları al (encode edilmişler)
    X = X.select_dtypes(include=np.number)

    print(f"  Feature sayısı: {X.shape[1]}")
    print(f"  Toplam örnek  : {len(y):,}")

    # Stratified split: her sette aynı sınıf oranını korur
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y          # ← sınıf oranını koru!
    )

    print(f"\n  Train seti: {len(X_train):,} örnek")
    print(f"    Pozitif (1): {y_train.sum():,} ({y_train.mean()*100:.1f}%)")
    print(f"  Test seti : {len(X_test):,} örnek")
    print(f"    Pozitif (1): {y_test.sum():,} ({y_test.mean()*100:.1f}%)")

    # SMOTE — yalnızca train!
    print(f"\n[->] SMOTE uygulanıyor (yalnızca train)...")
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    print(f"  Train seti SONRA SMOTE: {len(X_train_sm):,} örnek")
    print(f"    Pozitif (1): {y_train_sm.sum():,} ({y_train_sm.mean()*100:.1f}%)")
    print(f"    Negatif (0): {(y_train_sm == 0).sum():,}")

    # Feature isimleri kaydet (backend için gerekecek)
    feature_isimleri = list(X.columns)
    joblib.dump(feature_isimleri, os.path.join(MODEL_DIR, "feature_names.pkl"))
    print(f"\n[OK] Feature isimleri kaydedildi: {MODEL_DIR}/feature_names.pkl")

    return X_train_sm, X_test, y_train_sm, y_test, feature_isimleri


# ============================================================
# FONKSİYON 8: Görselleştirme
# ============================================================
def temizleme_gorsellestir(df_oncesi, df_sonrasi, y_train_sm):
    """SMOTE öncesi/sonrası sınıf dağılımını görselleştirir."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor(COLORS["bg"])

    onceki_dist = df_oncesi["readmitted_binary"].value_counts()
    sonraki_dist = pd.Series(y_train_sm).value_counts()

    # 1. Orijinal Dağılım
    ax1 = axes[0]
    ax1.set_facecolor(COLORS["bg"])
    bars1 = ax1.bar(["Düşük Risk\n(0)", "Yüksek Risk\n(1)"],
                    [onceki_dist.get(0, 0), onceki_dist.get(1, 0)],
                    color=[COLORS["secondary"], COLORS["danger"]])
    ax1.set_title("Orijinal Dağılım", fontweight="bold")
    ax1.set_ylabel("Örnek Sayısı")
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 200,
                 f"{int(bar.get_height()):,}", ha="center", va="bottom")

    # 2. SMOTE Sonrası
    ax2 = axes[1]
    ax2.set_facecolor(COLORS["bg"])
    bars2 = ax2.bar(["Düşük Risk\n(0)", "Yüksek Risk\n(1)"],
                    [sonraki_dist.get(0, 0), sonraki_dist.get(1, 0)],
                    color=[COLORS["secondary"], COLORS["danger"]])
    ax2.set_title("SMOTE Sonrası (Train)", fontweight="bold")
    ax2.set_ylabel("Örnek Sayısı")
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 200,
                 f"{int(bar.get_height()):,}", ha="center", va="bottom")

    # 3. Özellik Korelasyon Haritası (seçili sütunlar)
    ax3 = axes[2]
    ax3.set_facecolor(COLORS["bg"])
    secili = ["time_in_hospital", "num_medications", "num_lab_procedures",
              "number_diagnoses", "readmitted_binary"]
    mevcut_secili = [s for s in secili if s in df_oncesi.columns]
    korelasyon = df_oncesi[mevcut_secili].corr()
    sns.heatmap(korelasyon, annot=True, fmt=".2f", cmap="RdYlGn",
                ax=ax3, cbar=True, linewidths=0.5)
    ax3.set_title("Özellik Korelasyonu", fontweight="bold")
    ax3.tick_params(axis="x", rotation=45)

    plt.suptitle("ReadmitAI — Veri Temizleme Analizi",
                 fontsize=13, fontweight="bold", color=COLORS["text"])
    plt.tight_layout()

    kayit = os.path.join(FIGURES_DIR, "02_veri_temizleme.png")
    plt.savefig(kayit, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Grafik kaydedildi: {kayit}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("="*60)
    print("  ReadmitAI — Aşama 2: Veri Temizleme")
    print("="*60)

    # Adım 1: Yükle
    df = veri_yukle()
    df_orijinal = df.copy()

    # Adım 2: Sütun temizleme
    df = sutun_temizle(df)

    # Adım 3: ICD-9 teşhis gruplama
    df = teshis_grupla(df)

    # Adım 4: Kategorik encoding
    df = kategorik_encode(df)

    # Adım 5: Eksik değer doldurma
    df = eksik_doldur(df)

    # Adım 6: Outlier raporu
    outlier_analiz(df)

    # Adım 7: Train/Test Split + SMOTE
    X_train, X_test, y_train, y_test, features = veri_bol_ve_dengele(df)

    # Adım 8: Görselleştir
    temizleme_gorsellestir(df_orijinal, df, y_train)

    # Adım 9: Kaydet
    print("\n[->] Temiz veri kaydediliyor...")

    train_df = pd.DataFrame(X_train, columns=features)
    train_df["readmitted_binary"] = y_train.values
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    train_df.to_csv(train_path, index=False)

    test_df = pd.DataFrame(X_test, columns=features)
    test_df["readmitted_binary"] = y_test.values
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    test_df.to_csv(test_path, index=False)

    temiz_path = os.path.join(PROCESSED_DIR, "temiz_veri.csv")
    df.to_csv(temiz_path, index=False)

    print(f"[OK] Train seti: {train_path} ({len(train_df):,} satır)")
    print(f"[OK] Test seti : {test_path} ({len(test_df):,} satır)")
    print(f"[OK] Tam temiz veri: {temiz_path}")

    print("\n" + "="*60)
    print("  DONE Aşama 2 tamamlandı!")
    print("  Sıradaki adım: python 03_model_egitim.py")
    print("="*60)


if __name__ == "__main__":
    main()
