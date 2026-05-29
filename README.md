<div align="center">

# 🏥 ReadmitAI

### Yapay Zeka Destekli Hasta Yeniden Yatış Tahmin Sistemi

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://reactjs.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-FF6600?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![SHAP](https://img.shields.io/badge/SHAP-0.45-blueviolet?style=for-the-badge)](https://shap.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

**Diyabetik hastaların 30 gün içinde yeniden hastaneye yatış riskini tahmin eden, uçtan uca makine öğrenmesi pipeline'ı ve klinik karar destek arayüzü.**

[Demo](#-ekran-görüntüleri) · [Kurulum](#-hızlı-başlangıç) · [Mimari](#%EF%B8%8F-sistem-mimarisi) · [Model Performansı](#-model-performansı)

</div>

---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Öne Çıkan Özellikler](#-öne-çıkan-özellikler)
- [Ekran Görüntüleri](#-ekran-görüntüleri)
- [Sistem Mimarisi](#%EF%B8%8F-sistem-mimarisi)
- [Teknoloji Yığını](#-teknoloji-yığını)
- [Hızlı Başlangıç](#-hızlı-başlangıç)
- [Pipeline Detayları](#-pipeline-detayları)
- [Model Performansı](#-model-performansı)
- [Veri Analizi ve Görselleştirmeler](#-veri-analizi-ve-görselleştirmeler)
- [API Dokümantasyonu](#-api-dokümantasyonu)
- [Teknik Kararlar](#-teknik-kararlar)
- [Proje Yapısı](#-proje-yapısı)
- [Öğrenilen Kavramlar](#-öğrenilen-kavramlar)

---

## 🎯 Proje Hakkında

**ReadmitAI**, UCI Diabetic Readmission veri seti üzerinde eğitilmiş makine öğrenmesi ve derin öğrenme modelleri ile diyabetik hastaların **30 gün içinde yeniden hastaneye yatış riskini** tahmin eden bir klinik karar destek sistemidir (CDSS).

| Özellik | Detay |
|:--------|:------|
| **Veri Seti** | UCI Diabetic Readmission — 101.766 kayıt, 50 sütun |
| **Problem Tipi** | İkili sınıflandırma (Binary Classification) |
| **Ana Model** | XGBoost (AUC-ROC: 0.5821) |
| **Derin Öğrenme** | PyTorch MLP (256 → 128 → 64 → 1) |
| **Backend** | FastAPI + Uvicorn (REST API) |
| **Frontend** | React 18 + Vite (SPA Dashboard) |
| **Açıklanabilirlik** | SHAP (SHapley Additive exPlanations) |

> **💡 Klinik Motivasyon:** Diyabetik hastaların ~11.2%'si 30 gün içinde yeniden hastaneye yatırılmaktadır. Erken risk tespiti ile gereksiz yatışlar önlenebilir, sağlık maliyetleri düşürülebilir ve hasta bakım kalitesi artırılabilir.

---

## ✨ Öne Çıkan Özellikler

<table>
<tr>
<td width="50%">

### 🤖 Makine Öğrenmesi
- 4 farklı model karşılaştırması (LR, RF, XGBoost, MLP)
- SMOTE ile sınıf dengeleme (yalnızca eğitim verisinde)
- ICD-9 kodu ile feature engineering
- SHAP ile model yorumlanabilirliği

</td>
<td width="50%">

### 🖥️ Full-Stack Uygulama
- React dashboard ile interaktif arayüz
- FastAPI ile RESTful API
- Gerçek zamanlı risk tahmini
- Kural tabanlı fallback mekanizması

</td>
</tr>
<tr>
<td width="50%">

### 📊 Keşifsel Veri Analizi
- 101.766 hasta kaydının detaylı EDA'sı
- Yaş, cinsiyet, ilaç, teşhis bazlı analizler
- Korelasyon matrisleri ve dağılım grafikleri
- Otomatik görselleştirme pipeline'ı

</td>
<td width="50%">

### 🧠 Açıklanabilir AI (XAI)
- SHAP Beeswarm analizi
- SHAP Waterfall grafikleri
- Feature importance sıralaması
- Her tahmin için etki analizi barları

</td>
</tr>
</table>

---

## 📸 Ekran Görüntüleri

### Klinik Gösterge Paneli (Dashboard)

Toplanılan ve temizlenen 101.766 hastanın makine öğrenmesi istatistiklerini gösteren ana gösterge paneli. Yaş gruplarına göre klinik dağılım grafiği ve yeniden yatış risk profili pasta grafiği yer almaktadır.

<p align="center">
  <img src="img/1.png" alt="Dashboard — Klinik Durum Gösterge Paneli" width="100%"/>
</p>

---

### Klinik Karar Destek AI (CDSS) — Hasta Tahmin Formu

Hastanın klinik bilgilerini (yaş, ilaç sayısı, insülin durumu, ICD-9 teşhis sınıfı vb.) girerek XGBoost modelinden gerçek zamanlı risk tahmini alın. Sonuçlar, SHAP tabanlı etki analizi barlarıyla birlikte gösterilir.

<p align="center">
  <img src="img/2.png" alt="CDSS — Düşük Risk Örneği (Güveni Sağladı)" width="100%"/>
</p>

<p align="center">
  <img src="img/3.png" alt="CDSS — Yüksek Risk Örneği (%89.2)" width="100%"/>
</p>

<p align="center">
  <img src="img/4.png" alt="CDSS — Farklı Hasta Profili Tahmini" width="100%"/>
</p>

---

### Geçmiş Hasta Analiz Kayıtları

Oturum boyunca gerçekleştirilen tüm tahminlerin teşhis sınıfı, yaş aralığı, yatış süresi, ilaç/işlem sayısı, AI güven puanı ve nihai karar bilgileriyle birlikte tutulduğu kayıt tablosu.

<p align="center">
  <img src="img/5.png" alt="Geçmiş Hasta Analiz Kayıtları Tablosu" width="100%"/>
</p>

---

## 🏗️ Sistem Mimarisi

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ReadmitAI — Mimari                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌───────────────────────┐  │
│  │  Kaggle API  │───▶│  01_veri_    │───▶│  data/raw/            │  │
│  │  (UCI Data)  │    │  toplama.py  │    │  diabetic_data.csv    │  │
│  └──────────────┘    └──────────────┘    └───────────┬───────────┘  │
│                                                       │             │
│                      ┌──────────────┐    ┌───────────▼───────────┐  │
│                      │  02_veri_    │───▶│  data/processed/      │  │
│                      │  temizleme.py│    │  train.csv / test.csv │  │
│                      └──────────────┘    └───────────┬───────────┘  │
│                                                       │             │
│                ┌─────────────┬────────────────────────┤             │
│                │             │                        │             │
│     ┌──────────▼──┐  ┌──────▼───────┐  ┌─────────────▼──────────┐  │
│     │  03_model_  │  │  04_derin_   │  │  05_model_             │  │
│     │  egitim.py  │  │  ogrenme.py  │  │  karsilastirma.py      │  │
│     │ (LR/RF/XGB) │  │ (PyTorch MLP)│  │  (SHAP + Final)       │  │
│     └──────┬──────┘  └──────┬───────┘  └─────────────┬──────────┘  │
│            │                │                        │             │
│     ┌──────▼────────────────▼────────────────────────▼──────────┐  │
│     │                    model/                                  │  │
│     │  xgboost_readmit.pkl │ mlp_readmit.pt │ scaler.pkl        │  │
│     └───────────────────────────────┬────────────────────────────┘  │
│                                     │                              │
│     ┌───────────────────────────────▼────────────────────────────┐  │
│     │              FastAPI Backend (main.py)                      │  │
│     │  /predict  │  /stats  │  /health  │  /docs (Swagger)       │  │
│     └───────────────────────────────┬────────────────────────────┘  │
│                                     │  REST API (JSON)             │
│     ┌───────────────────────────────▼────────────────────────────┐  │
│     │              React Frontend (App.jsx)                       │  │
│     │  Dashboard  │  CDSS Tahmin  │  Hasta Kayıtları              │  │
│     └────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🛠 Teknoloji Yığını

### Veri İşleme & ML
| Teknoloji | Sürüm | Kullanım Amacı |
|:----------|:------|:---------------|
| **Python** | 3.12 | Ana programlama dili |
| **Pandas** | 2.2.2 | Veri manipülasyonu |
| **NumPy** | 1.26.4 | Sayısal hesaplama |
| **Scikit-learn** | 1.5.0 | ML modelleri, ön işleme |
| **XGBoost** | 2.0.3 | Gradient boosting sınıflandırıcı |
| **Imbalanced-learn** | 0.12.3 | SMOTE (sınıf dengeleme) |
| **PyTorch** | 2.3.1 | Derin öğrenme (MLP) |
| **SHAP** | 0.45.1 | Model açıklanabilirliği |

### Görselleştirme
| Teknoloji | Sürüm | Kullanım Amacı |
|:----------|:------|:---------------|
| **Matplotlib** | 3.9.0 | Statik grafikler |
| **Seaborn** | 0.13.2 | İstatistiksel görselleştirme |
| **Plotly** | 5.22.0 | İnteraktif grafikler |
| **Recharts** | — | React grafik bileşenleri |

### Backend & Frontend
| Teknoloji | Sürüm | Kullanım Amacı |
|:----------|:------|:---------------|
| **FastAPI** | 0.111.0 | REST API framework |
| **Uvicorn** | 0.30.1 | ASGI web server |
| **Pydantic** | 2.7.4 | Veri doğrulama ve şema |
| **React** | 18 | Frontend SPA framework |
| **Vite** | 8.x | Frontend build aracı |
| **Lucide React** | — | İkon kütüphanesi |

---

## 🚀 Hızlı Başlangıç

### Ön Koşullar

- **Python 3.10+** yüklü olmalı
- **Node.js 18+** ve **npm** yüklü olmalı
- **Kaggle API Token** (`~/.kaggle/kaggle.json`) — sadece veriyi sıfırdan çekmek için gerekli

### 1. Repository'yi Klonlayın

```bash
git clone https://github.com/<KULLANICI_ADI>/ReadmitAI.git
cd ReadmitAI
```

### 2. Python Bağımlılıklarını Kurun

```bash
# (Önerilen) Sanal ortam oluşturun
python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# Bağımlılıkları yükleyin
pip install -r requirements.txt
```

### 3. ML Pipeline'ı Çalıştırın (Opsiyonel)

> **Not:** `model/` klasöründe eğitilmiş modeller zaten mevcuttur. Bu adım yalnızca modeli sıfırdan eğitmek istiyorsanız gereklidir.

```bash
python 01_veri_toplama.py          # Kaggle'dan veri çek + EDA grafikleri
python 02_veri_temizleme.py        # Temizleme + ICD-9 gruplama + SMOTE
python 03_model_egitim.py          # LR, Random Forest, XGBoost eğitimi
python 04_derin_ogrenme.py         # PyTorch MLP eğitimi
python 05_model_karsilastirma.py   # SHAP analizi + final karşılaştırma
```

### 4. Backend'i Başlatın

```bash
cd backend
uvicorn main:app --reload --port 8000
```

> **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)

### 5. Frontend'i Başlatın

```bash
cd fronted
npm install
npm run dev
```

> **Uygulama:** [http://localhost:5173](http://localhost:5173)

---

## 🔬 Pipeline Detayları

### Adım 1 — Veri Toplama (`01_veri_toplama.py`)
- Kaggle API üzerinden UCI Diabetic Readmission veri setinin otomatik indirilmesi
- 101.766 hasta kaydı, 50 sütun
- Keşifsel Veri Analizi (EDA): hedef değişken dağılımı, yaş grubu bazlı analiz, ilaç sayısı dağılımı
- `"?"` karakterinin `NaN` olarak ele alınması

### Adım 2 — Veri Temizleme (`02_veri_temizleme.py`)
- Eksik veri doldurma (mod ve median stratejileri)
- 15.000+ ICD-9 teşhis kodunun 9 klinik kategoriye indirgenmesi
- Ordinal, Label ve Binary encoding uygulanması
- SMOTE ile sınıf dengeleme (yalnızca eğitim verisinde — data leakage önleme)
- Korelasyon matrisi ve feature dağılımı analizi

### Adım 3 — Model Eğitimi (`03_model_egitim.py`)
- Logistic Regression (baseline)
- Random Forest (ensemble)
- **XGBoost** (ana model — en yüksek AUC-ROC)
- Feature Importance analizi (Gain bazlı)
- Cross-validation ve metrik raporlama

### Adım 4 — Derin Öğrenme (`04_derin_ogrenme.py`)
- PyTorch MLP: `Input → 256 → 128 → 64 → 1`
- BatchNorm + Dropout (0.3) regularization
- Early Stopping ile overfitting önleme
- BCE Loss + Adam optimizer
- Learning rate scheduler

### Adım 5 — Model Karşılaştırma (`05_model_karsilastirma.py`)
- 4 modelin tüm metrikler üzerinden final karşılaştırması
- SHAP Beeswarm, Bar ve Waterfall grafikleri
- En iyi modelin (XGBoost) seçimi ve raporlanması

---

## 📈 Model Performansı

### Karşılaştırmalı Sonuçlar

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | Eğitim Süresi |
|:------|:--------:|:---------:|:------:|:--:|:-------:|:-------------:|
| Logistic Regression | 0.6446 | 0.1318 | 0.3910 | 0.1971 | 0.5412 | 35.08s |
| Random Forest | 0.6985 | 0.1340 | 0.3118 | 0.1875 | 0.5467 | 18.99s |
| **XGBoost** ⭐ | **0.7637** | **0.1612** | **0.2660** | **0.2007** | **0.5821** | **11.69s** |
| MLP (PyTorch) | 0.7579 | 0.1473 | 0.2444 | 0.1838 | 0.5585 | — |

> **🏆 Şampiyon Model:** XGBoost — en yüksek AUC-ROC (0.5821), accuracy (76.37%) ve F1 skoru (0.2007) ile seçilmiştir.

### Final Model Karşılaştırması

<p align="center">
  <img src="outputs/figures/05_final_karsilastirma.png" alt="Final Model Karşılaştırması — AUC-ROC ve Metrikler" width="100%"/>
</p>

---

## 📊 Veri Analizi ve Görselleştirmeler

### Keşifsel Veri Analizi (EDA)

Veri setinin hedef değişken dağılımı, hastanede kalış süresi, yaş grubuna göre yeniden yatış oranı ve ilaç sayısı dağılımlarının detaylı analizi:

<p align="center">
  <img src="outputs/figures/01_eda_grafikleri.png" alt="ReadmitAI — Keşifsel Veri Analizi" width="100%"/>
</p>

### Veri Temizleme & SMOTE Analizi

Orijinal sınıf dengesizliği (90.409 vs 11.357) ve SMOTE sonrası dengeli eğitim verisi. Özellik korelasyon matrisi:

<p align="center">
  <img src="outputs/figures/02_veri_temizleme.png" alt="Veri Temizleme — SMOTE ve Korelasyon" width="100%"/>
</p>

### XGBoost — En Önemli 20 Özellik

Modelin karar verirken en çok hangi özelliklere baktığını gösteren Gain bazlı feature importance sıralaması:

<p align="center">
  <img src="outputs/figures/03_feature_importance.png" alt="XGBoost Feature Importance — Top 20" width="80%"/>
</p>

### Derin Öğrenme — MLP Eğitim Eğrisi

PyTorch MLP modelinin eğitim ve doğrulama kayıp eğrileri ile tüm modellerin karşılaştırmalı metrik grafikleri:

<p align="center">
  <img src="outputs/figures/04_derin_ogrenme.png" alt="PyTorch MLP Eğitim Eğrisi ve Model Karşılaştırması" width="100%"/>
</p>

### SHAP Analizi — Açıklanabilir AI

Her özelliğin model çıktısına olan etkisini gösteren SHAP Beeswarm grafiği. Kırmızı noktalar yüksek değerleri, mavi noktalar düşük değerleri temsil eder:

<p align="center">
  <img src="outputs/figures/05_shap_beeswarm.png" alt="SHAP Beeswarm — Özellik Etki Analizi" width="70%"/>
</p>

---

## 🔌 API Dokümantasyonu

Backend çalıştırıldığında **Swagger UI** üzerinden interaktif API dokümantasyonuna erişebilirsiniz: [http://localhost:8000/docs](http://localhost:8000/docs)

### Endpoints

| Yöntem | Endpoint | Açıklama |
|:-------|:---------|:---------|
| `GET` | `/` | API bilgi sayfası |
| `GET` | `/health` | Servis sağlık durumu kontrolü |
| `GET` | `/stats` | Dashboard istatistikleri |
| `POST` | `/predict` | Hasta verisiyle risk tahmini |
| `GET` | `/docs` | Swagger UI (interaktif) |
| `GET` | `/redoc` | ReDoc (alternatif dokümantasyon) |

### Örnek İstek (cURL)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 6,
    "gender": 1,
    "time_in_hospital": 5,
    "num_medications": 20,
    "num_procedures": 2,
    "number_diagnoses": 8,
    "insulin": 2,
    "diabetesMed": 1,
    "change": 1
  }'
```

### Örnek Yanıt

```json
{
  "risk_skoru": 0.6234,
  "risk_sinifi": "Yüksek Risk",
  "risk_etiketi": 1,
  "model_turu": "XGBoost",
  "shap_faktorler": [
    { "ozellik": "İnsülin Değişimi", "etki": 0.1, "yon": "risk artırıyor" },
    { "ozellik": "Çok İlaç", "etki": 0.08, "yon": "risk artırıyor" }
  ]
}
```

---

## 💡 Teknik Kararlar

### Neden XGBoost?
- Tablo/yapısal veri için **state-of-the-art** performans
- Yerleşik regularization ile **overfitting direnci**
- SHAP ile tam **yorumlanabilirlik** desteği
- C++ backend sayesinde yüksek **eğitim hızı** (11.69s)

### Neden SMOTE Yalnızca Eğitim Verisine?
- **Data leakage önleme:** Test seti gerçek dünyadaki dağılımı yansıtmalıdır
- Yapay üretilmiş örnekler test setinde bulunmamalıdır
- Bu yaklaşım, modelin gerçek performansının doğru ölçülmesini sağlar

### Neden ICD-9 Gruplama?
- 15.000+ farklı teşhis kodu → model için aşırı **kardinalite**
- 9 klinik kategoriye indirgeme hem **klinik anlamı** korur hem model gücünü artırır
- Sparse encoding yerine dense representation avantajı

### Neden Kural Tabanlı Fallback?
- Backend çevrimdışıyken bile uygulamanın **çökmemesi** garanti altına alınır
- Basit ama klinik olarak anlamlı **kural motoru**
- Kullanıcıya her durumda bir sonuç döndürebilme yeteneği

---

## 📁 Proje Yapısı

```
ReadmitAI/
│
├── 📄 01_veri_toplama.py            # Kaggle API ile veri çekme + EDA
├── 📄 02_veri_temizleme.py          # Temizleme, encoding, SMOTE
├── 📄 03_model_egitim.py            # LR, Random Forest, XGBoost eğitimi
├── 📄 04_derin_ogrenme.py           # PyTorch MLP + Early Stopping
├── 📄 05_model_karsilastirma.py     # SHAP analizi + final karşılaştırma
├── 📄 requirements.txt             # Python bağımlılıkları
├── 📄 README.md                     # Bu dosya
│
├── 📂 backend/
│   ├── main.py                      # FastAPI REST API
│   └── model/                       # Backend model kopyası
│       ├── xgboost_readmit.pkl
│       ├── feature_names.pkl
│       └── scaler.pkl
│
├── 📂 fronted/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx                  # React ana bileşen (3 sekme)
│       ├── App.css                  # Dashboard tasarımı
│       └── index.css                # Global stiller
│
├── 📂 data/
│   ├── raw/                         # Ham Kaggle verisi
│   └── processed/                   # Temizlenmiş train/test CSV
│
├── 📂 model/
│   ├── xgboost_readmit.pkl          # Eğitilmiş XGBoost modeli
│   ├── mlp_readmit.pt               # PyTorch MLP ağırlıkları
│   ├── scaler.pkl                   # StandardScaler
│   ├── feature_names.pkl            # Özellik isimleri
│   ├── ml_metrikler.csv             # ML model metrikleri
│   └── tum_metrikler.csv            # Tüm modellerin metrikleri
│
├── 📂 outputs/figures/              # Pipeline tarafından üretilen grafikler
│   ├── 01_eda_grafikleri.png
│   ├── 02_veri_temizleme.png
│   ├── 03_model_egitim.png
│   ├── 03_feature_importance.png
│   ├── 04_derin_ogrenme.png
│   ├── 05_final_karsilastirma.png
│   ├── 05_shap_bar.png
│   ├── 05_shap_beeswarm.png
│   └── 05_shap_waterfall.png
│
└── 📂 img/                          # Uygulama ekran görüntüleri
    ├── 1.png                        # Dashboard
    ├── 2.png                        # CDSS — Düşük risk
    ├── 3.png                        # CDSS — Yüksek risk
    ├── 4.png                        # CDSS — Farklı profil
    └── 5.png                        # Hasta kayıtları
```

---

## 📚 Öğrenilen Kavramlar

Bu proje kapsamında aşağıdaki kavramlar uygulamalı olarak öğrenilmiştir:

| Kategori | Kavramlar |
|:---------|:----------|
| **Veri Ön İşleme** | `na_values=["?"]` ile gizli eksik değer tespiti, Ordinal / Label / Binary Encoding, ICD-9 feature engineering |
| **Sınıf Dengesizliği** | SMOTE (Synthetic Minority Oversampling), Data Leakage riski ve önleme, Accuracy yanıltıcılığı → AUC-ROC doğru metrik |
| **Model Eğitimi** | Grid Search, Cross-Validation, Regularization (L1/L2), XGBoost hiperparametre optimizasyonu |
| **Derin Öğrenme** | PyTorch model tanımlama, BatchNorm + Dropout, Early Stopping, Learning Rate Scheduling |
| **Açıklanabilir AI** | SHAP değerleri, Beeswarm / Bar / Waterfall grafikleri, Model yorumlanabilirliği |
| **Backend Geliştirme** | FastAPI + Pydantic ile tip güvenli REST API, Swagger UI otomatik dokümantasyon, CORS yönetimi |
| **Frontend Geliştirme** | React 18 hooks, Recharts ile veri görselleştirme, Responsive dashboard tasarımı |

---

<div align="center">

### 🌟 Projeyi beğendiyseniz ⭐ vermeyi unutmayın!

**ReadmitAI** — Yapay Zeka ile Sağlıkta Erken Uyarı Sistemi

</div>
