# 📊 Müşteri Kaybı Tahmini | Customer Churn Prediction
> **📓 Kaggle Notebook:** [Customer Churn Prediction – Kaggle Notebook](https://www.kaggle.com/code/seymakulak/customer-churn-prediction)

>
> Bu GitHub projesi, Kaggle Notebook üzerinde gerçekleştirilen müşteri kaybı analizi ve makine öğrenmesi çalışmalarının modüler, yeniden kullanılabilir ve test edilebilir bir Python proje yapısına dönüştürülmesiyle oluşturulmuştur. Veri analizi, model eğitimi, değerlendirme ve SHAP tabanlı model açıklanabilirliği çalışmaları ayrı bileşenler hâlinde yapılandırılmıştır.
\<p align="center">
&#x20; \<strong>Makine Öğrenmesi · Veri Bilimi · Açıklanabilir Yapay Zekâ\</strong>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.10-blue?logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/SHAP-Explainable%20AI-purple](https://img.shields.io/badge/SHAP-Explainable%20AI-purple)" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Completed-success](https://img.shields.io/badge/Status-Completed-success)" />
\</p>

\<p align="center">
&#x20; \<em>Telekomünikasyon müşterilerinin hizmetten ayrılma olasılığını tahmin eden, uçtan uca bir makine öğrenmesi projesi.\</em>
\</p>

---

## 🎯 Proje Hakkında

Müşteri kaybı (Customer Churn), abonelik tabanlı işletmeler için önemli sorunlardan biridir. Mevcut müşterilerin hizmetten ayrılması, işletmelerin gelirlerini ve müşteri bağlılığını olumsuz etkileyebilir.

Bu projenin amacı, müşterilerin hizmetten ayrılıp ayrılmayacağını tahmin edebilen makine öğrenmesi modelleri geliştirmek ve müşteri kaybıyla ilişkili önemli değişkenleri belirlemektir.

Ayrıca SHAP (SHapley Additive exPlanations) kullanılarak modelin tahminlerini hangi özelliklere dayanarak oluşturduğu incelenmiştir.

### Projenin Amaçları

- Müşteri kaybı verilerini analiz etmek ve anlamlandırmak.
- Keşifsel veri analizi gerçekleştirmek.
- Müşteri özellikleri ile churn arasındaki ilişkileri incelemek.
- İstatistiksel testler uygulamak.
- Veri ön işleme ve özellik mühendisliği gerçekleştirmek.
- Farklı makine öğrenmesi algoritmalarını karşılaştırmak.
- Hiperparametre optimizasyonu yapmak.
- Modelleri farklı performans metrikleriyle değerlendirmek.
- SHAP kullanarak model tahminlerini açıklamak.

---

## 📚 İçindekiler

1. [Veri Seti](#-veri-seti)
2. [Kullanılan Teknolojiler](#-kullanılan-teknolojiler)
3. [Proje Klasör Yapısı](#-proje-klasör-yapısı)
4. [Keşifsel Veri Analizi](#-1-keşifsel-veri-analizi-eda)
5. [İstatistiksel Analiz](#-2-istatistiksel-analiz)
6. [Veri Ön İşleme ve Özellik Mühendisliği](#-3-veri-ön-işleme-ve-özellik-mühendisliği)
7. [Model Eğitimi ve Karşılaştırması](#-4-model-eğitimi-ve-karşılaştırması)
8. [Hiperparametre Optimizasyonu](#-5-hiperparametre-optimizasyonu)
9. [Model Değerlendirme](#-6-model-değerlendirme)
10. [SHAP Analizi](#-7-açıklanabilir-yapay-zekâ-shap)
11. [Kurulum ve Çalıştırma](#-8-kurulum-ve-çalıştırma)
12. [Testler](#-9-testler)
13. [Sınırlılıklar](#-10-sınırlılıklar)
14. [Gelecekteki Geliştirmeler](#-11-gelecekteki-geliştirmeler)
15. [Geliştirici](#-geliştirici)

---

## 📁 Veri Seti

**Kaynak:** [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Projede telekomünikasyon sektörüne ait müşteri bilgilerini içeren Telco Customer Churn veri seti kullanılmıştır.

| Özellik                          |          Değer |
| :------------------------------- | -------------: |
| Toplam kayıt                     |      **7.043** |
| Orijinal sütun sayısı            |         **21** |
| Hedef değişken                   |        `Churn` |
| Kaybedilen müşteriler (`Yes`)    | 1.869 (%26,54) |
| Hizmette kalan müşteriler (`No`) | 5.174 (%73,46) |

Hedef değişken olan `Churn` iki sınıftan oluşmaktadır:

- `Yes`: Müşteri hizmetten ayrılmıştır.
- `No`: Müşteri hizmette kalmaya devam etmektedir.

> **Veri seti notu:** Orijinal CSV dosyası lisans ve kullanım koşulları ayrıca kontrol edilmek üzere GitHub deposuna eklenmemiştir. Veri seti Kaggle bağlantısından indirilerek `data/` klasörüne yerleştirilmelidir.

Beklenen dosya adı:

`WA_Fn-UseC_-Telco-Customer-Churn.csv`

---

## 🛠️ Kullanılan Teknolojiler

| Teknoloji    | Kullanım Amacı                |
| :----------- | :---------------------------- |
| Python       | Proje geliştirme dili         |
| Pandas       | Veri işleme ve analizi        |
| NumPy        | Sayısal işlemler              |
| SciPy        | İstatistiksel analiz          |
| Scikit-learn | Makine öğrenmesi ve ön işleme |
| Matplotlib   | Veri görselleştirme           |
| Seaborn      | İstatistiksel görselleştirme  |
| SHAP         | Model açıklanabilirliği       |
| Joblib       | Model kaydetme ve yükleme     |
| Pytest       | Birim testleri                |

---

## 🏗️ Proje Klasör Yapısı

```text
customer-churn-prediction/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── customer-churn-prediction.ipynb
│
├── reports/
│   ├── figures/
│   ├── shap_feature_importance.csv
│   ├── shap_feature_importance.png
│   └── shap_summary_plot.png
│
├── src/
│   ├── analysis/
│   │   ├── eda.py
│   │   └── statistical_analysis.py
│   │
│   ├── data/
│   │   └── data_loader.py
│   │
│   ├── evaluation/
│   │   └── evaluate.py
│   │
│   ├── explainability/
│   │   └── shap_analysis.py
│   │
│   ├── features/
│   │   └── preprocessing.py
│   │
│   ├── inference/
│   │   └── predict.py
│   │
│   ├── models/
│   │   ├── model_factory.py
│   │   └── train.py
│   │
│   ├── run_analysis.py
│   ├── run_evaluation.py
│   ├── run_shap_analysis.py
│   ├── run_training.py
│   └── run_tuning.py
│
├── tests/
│   ├── test_data_loader.py
│   └── test_preprocessing.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔍 1. Keşifsel Veri Analizi (EDA)

Veri setinin yapısını anlamak, müşteri davranışlarını incelemek ve müşteri kaybıyla ilişkili olabilecek değişkenleri belirlemek amacıyla keşifsel veri analizi gerçekleştirilmiştir.

### Öne Çıkan Bulgular

- Genel müşteri kayıp oranı %26,54'tür.
- Aylık sözleşmeye sahip müşterilerde churn oranı daha yüksektir.
- Müşteri kullanım süresi azaldıkça churn oranının yükseldiği gözlemlenmiştir.
- Aylık ücretleri yüksek olan müşterilerde churn oranı daha yüksektir.
- Elektronik çek ile ödeme yapan müşterilerde görece yüksek churn oranı görülmüştür.

### Sözleşme Türüne Göre Müşteri Kaybı

| Sözleşme Türü  | Churn Oranı |
| :------------- | ----------: |
| Month-to-month |  **%42,71** |
| One year       |      %11,27 |
| Two year       |       %2,83 |

> **Temel gözlem:** Aylık sözleşmeye sahip müşterilerde müşteri kaybı oranı, iki yıllık sözleşmeye sahip müşterilere kıyasla belirgin şekilde yüksektir.

---

## 📐 2. İstatistiksel Analiz

Değişkenler ile müşteri kaybı arasındaki ilişkileri incelemek amacıyla istatistiksel testler uygulanmıştır.

### Ki-Kare Bağımsızlık Testi

Sözleşme türü ile müşteri kaybı arasındaki ilişki Ki-Kare testi kullanılarak incelenmiştir.

| Metrik              |     Sonuç |
| :------------------ | --------: |
| Ki-Kare istatistiği | 1184.5966 |
| p-değeri            | 5.86e-258 |
| Serbestlik derecesi |         2 |
| Cramér's V          |    0.4101 |

Sonuçlar, sözleşme türü ile müşteri kaybı arasında istatistiksel olarak anlamlı bir ilişki bulunduğunu göstermektedir.

### Mann-Whitney U Testi

Churn ve churn olmayan müşteri gruplarının sayısal değişken dağılımlarını karşılaştırmak amacıyla Mann-Whitney U testi uygulanmıştır.

İncelenen değişkenler:

- `Tenure`
- `MonthlyCharges`
- `TotalCharges`

Üç değişkende de gruplar arasında istatistiksel olarak anlamlı dağılım farklılıkları gözlemlenmiştir.

İstatistiksel anlamlılık tek başına nedensellik anlamına gelmemektedir.

---

## ⚙️ 3. Veri Ön İşleme ve Özellik Mühendisliği

Modelleme öncesinde veri kalitesini artırmak ve modelin kullanabileceği özellikleri hazırlamak amacıyla veri ön işleme çalışmaları gerçekleştirilmiştir.

### Uygulanan İşlemler

- `TotalCharges` sütununun sayısal veri tipine dönüştürülmesi.
- Eksik değerlerin incelenmesi ve giderilmesi.
- `TenureGroup` isimli yeni özellik oluşturulması.
- Hedef değişkenin sayısal olarak kodlanması.
- Müşteri kimlik sütununun model özelliklerinden çıkarılması.
- Sayısal ve kategorik değişkenler için ayrı ön işleme adımlarının uygulanması.

### Eksik Değer İşleme

`TotalCharges` sütununda 11 eksik değer tespit edilmiştir. Bu kayıtların tamamında `tenure = 0` olduğu ve hedef değişkenin `Churn = No` olduğu görülmüştür.

Bu nedenle eksik `TotalCharges` değerleri sıfır ile doldurulmuştur.

### Özellik Mühendisliği

Müşterilerin hizmet kullanım sürelerini gruplandırmak amacıyla `TenureGroup` isimli yeni bir özellik oluşturulmuştur.

| Grup | Kullanım Süresi |
| :--- | :-------------- |
| 1    | 0–6 Ay          |
| 2    | 7–12 Ay         |
| 3    | 13–24 Ay        |
| 4    | 25–48 Ay        |
| 5    | 49–72 Ay        |

### Veri Ön İşleme Pipeline'ı

| Değişken Türü         | Uygulanan İşlem                                |
| :-------------------- | :--------------------------------------------- |
| Sayısal değişkenler   | Median imputation ve StandardScaler            |
| TotalCharges          | Sabit değer (0) ile doldurma ve StandardScaler |
| Kategorik değişkenler | Most frequent imputation ve OneHotEncoder      |

Ön işleme adımları Scikit-learn `ColumnTransformer` ve `Pipeline` yapıları kullanılarak birleştirilmiştir.

---

## 🤖 4. Model Eğitimi ve Karşılaştırması

Müşteri kaybı tahmini için dört farklı sınıflandırma algoritması değerlendirilmiştir:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

Veri seti, sınıf dağılımı korunarak aşağıdaki şekilde ayrılmıştır:

| Veri Bölümü   | Oran |
| :------------ | ---: |
| Eğitim verisi |  %80 |
| Test verisi   |  %20 |
| Random State  |   42 |

Modellerin karşılaştırılmasında 5 katlı Stratified Cross-Validation kullanılmıştır.

### Çapraz Doğrulama Sonuçları

| Model                   |   Accuracy |  Precision |     Recall |   F1-Score |    ROC-AUC |
| :---------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| **Logistic Regression** | **0.8085** | **0.6751** | **0.5371** | **0.5978** |     0.8478 |
| Gradient Boosting       |     0.8044 |     0.6712 |     0.5157 |     0.5829 | **0.8496** |
| Random Forest           |     0.8040 |     0.6718 |     0.5137 |     0.5818 |     0.8456 |
| Decision Tree           |     0.7914 |     0.6345 |     0.5130 |     0.5649 |     0.8293 |

Başlangıç modelleri arasında Logistic Regression en yüksek çapraz doğrulama F1-score değerini elde etmiştir. Gradient Boosting ise en yüksek ROC-AUC değerine ulaşmıştır.

---

## 🎛️ 5. Hiperparametre Optimizasyonu

Logistic Regression ve Gradient Boosting modellerinin performansını iyileştirmek amacıyla RandomizedSearchCV kullanılmıştır.

### Optimizasyon Yapılandırması

| Parametre                |    Değer |
| :----------------------- | -------: |
| Arama iterasyonu         |       20 |
| Çapraz doğrulama katmanı |        5 |
| Optimizasyon metriği     | F1-score |
| Random State             |       42 |

### Optimize Edilen Logistic Regression

```text
C           : 0.00826
Class Weight: balanced
Solver      : lbfgs
Best CV F1  : 0.6336
```

### Optimize Edilen Gradient Boosting

```text
n_estimators    : 200
learning_rate   : 0.03
max_depth       : 3
min_samples_leaf: 20
subsample       : 0.8
Best CV F1      : 0.5903
```

Daha yüksek çapraz doğrulama F1-score ve Recall değerleri nedeniyle sonraki değerlendirme aşaması için Logistic Regression seçilmiştir.

---

## 📈 6. Model Değerlendirme

Optimize edilen Logistic Regression modeli ayrılmış test verisi üzerinde değerlendirilmiştir.

Precision ve Recall arasındaki dengeyi F1-score üzerinden değerlendirmek amacıyla, eğitim verisinden elde edilen out-of-fold tahminler kullanılarak **0.55 karar eşiği** seçilmiştir.

### Test Verisi Performans Sonuçları

| Metrik    |      Sonuç |
| :-------- | ---------: |
| Accuracy  |     0.7658 |
| Precision |     0.5426 |
| Recall    | **0.7487** |
| F1-Score  |     0.6292 |
| ROC-AUC   |     0.8436 |

### Confusion Matrix

|                  | Tahmin: No Churn | Tahmin: Churn |
| :--------------- | ---------------: | ------------: |
| Gerçek: No Churn |              799 |           236 |
| Gerçek: Churn    |               94 |           280 |

> **Değerlendirme:** Model, test verisindeki gerçek müşteri kayıplarının yaklaşık %74,87'sini doğru şekilde tespit etmiştir.

Seçilen karar eşiği müşteri kaybını tespit etmeye öncelik vermektedir. Bunun karşılığında yanlış pozitif tahmin sayısı artmaktadır.

---

## 🧠 7. Açıklanabilir Yapay Zekâ (SHAP)

Optimize edilen Logistic Regression modelinin tahminlerini yorumlamak amacıyla SHAP kullanılmıştır.

Analizde `LinearExplainer` kullanılarak model özelliklerinin tahminler üzerindeki etkileri incelenmiştir.

Ortalama mutlak SHAP değerleri hesaplanarak genel özellik önem sıralaması oluşturulmuştur.

### SHAP Feature Importance

Model tahminlerini en fazla etkileyen özelliklerin genel önem sıralaması:
![SHAP Feature Importance](reports/figures/shap_feature_importance.png)


### SHAP Summary Plot

Özellik değerlerinin model tahminlerini hangi yönde etkilediğini gösteren dağılım grafiği:
![SHAP Summary Plot](reports/figures/shap_summary_plot.png)


### Öne Çıkan SHAP Bulguları

| Özellik                        | Ortalama Mutlak SHAP |
| :----------------------------- | -------------------: |
| **tenure**                     |         **0.417849** |
| MonthlyCharges                 |             0.253563 |
| Contract_Month-to-month        |             0.231977 |
| InternetService_Fiber optic    |             0.147495 |
| Contract_Two year              |             0.146999 |
| TenureGroup_0-6 Months         |             0.132754 |
| OnlineSecurity_No              |             0.115151 |
| PaymentMethod_Electronic check |             0.106332 |
| TechSupport_No                 |             0.105141 |
| InternetService_DSL            |             0.104648 |

### Temel Gözlemler

- Düşük müşteri kullanım süresi, modelin churn tahminini artırma eğilimindedir.
- Yüksek aylık ücretler, churn tahminini artırma eğilimindedir.
- Aylık sözleşmeye sahip olmak pozitif SHAP değerleriyle ilişkilidir.
- İki yıllık sözleşmeye sahip olmak negatif SHAP değerleriyle ilişkilidir.
- Online Security ve Tech Support hizmetlerinin bulunmaması churn tahminini artırma eğilimindedir.

SHAP değerleri modelin öğrendiği ilişkileri ve tahmin davranışını açıklar; nedensel ilişkileri kanıtlamaz.

---

## 🚀 8. Kurulum ve Çalıştırma

### 1. Repoyu Klonlama

```bash
git clone https://github.com/sseymakulak/customer-churn-prediction.git

cd customer-churn-prediction
```

### 2. Sanal Ortam Oluşturma

```bash
python -m venv .venv
```

Windows üzerinde sanal ortamı etkinleştirme:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Gerekli Kütüphaneleri Yükleme

```bash
pip install -r requirements.txt
```

### 4. Veri Setini İndirme

Telco Customer Churn veri setini Kaggle üzerinden indirin ve CSV dosyasını `data/` klasörüne yerleştirin.

### 5. Keşifsel ve İstatistiksel Analiz

```bash
python -m src.run_analysis
```

### 6. Başlangıç Modellerini Eğitme ve Karşılaştırma

```bash
python -m src.run_training
```

### 7. Hiperparametre Optimizasyonu

```bash
python -m src.run_tuning
```

Bu işlem optimize edilen Logistic Regression modelini yerel `models/` klasörüne kaydeder.

### 8. Model Değerlendirme

```bash
python -m src.run_evaluation
```

### 9. SHAP Analizi

```bash
python -m src.run_shap_analysis
```

SHAP sonuçları ve görselleştirmeleri `reports/` klasörüne kaydedilir.

### 10. Testleri Çalıştırma

```bash
python -m pytest tests/ -v
```

---

## 🧪 9. Testler

Projede veri yükleme ve ön işleme işlemlerini doğrulamak amacıyla birim testleri bulunmaktadır.

Test kapsamı:

- Veri yükleme ve doğrulama.
- Veri ön işleme.
- Özellik hazırlama.

Geliştirme sırasında toplam **9 test başarıyla** çalıştırılmıştır.

---

## ⚠️ 10. Sınırlılıklar

- Veri seti belirli bir telekomünikasyon müşteri kitlesini temsil etmektedir. Sonuçlar farklı sektörlere doğrudan genellenemez.
- Hedef değişkende sınıf dengesizliği bulunmaktadır.
- Seçilen karar eşiği müşteri kaybını tespit etmeye öncelik verdiğinden yanlış pozitif tahminleri artırmaktadır.
- Test verisi geliştirme sürecinde daha önce incelendiği için tamamen bağımsız ve dokunulmamış bir son test kümesi olarak değerlendirilmemelidir.
- Hiperparametre optimizasyonu sonrasında aynı çapraz doğrulama düzeninden elde edilen out-of-fold tahminlerle eşik seçilmesi sonuçlarda bir miktar iyimserliğe neden olabilir.
- SHAP açıklamaları modelin davranışını gösterir; nedensellik kanıtı değildir.

