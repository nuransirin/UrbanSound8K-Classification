# UrbanSound8K ile Çevresel Ses Sınıflandırma ve Karşılaştırmalı Analiz

**Öğrenci:** Nuran Şirin (240711021)  
**Üniversite / Bölüm:** Atatürk Üniversitesi, Yapay Zekâ ve Veri Mühendisliği  
**Ders:** Derin Öğrenmeye Giriş  
**Öğretim elemanı:** Prof. Dr. Afshin Ebrahimi

## 1. Projenin amacı

Kentsel çevre seslerini 10 sınıfa ayırmak ve klasik makine öğrenmesi yaklaşımı ile iki derin öğrenme mimarisinin performansını karşılaştırmak hedeflenmiştir.

- **MFCC + SVM:** Klasik karşılaştırma modeli (baseline).
- **CNN:** Mel spektrogramlarından zaman-frekans özellikleri öğrenen evrişimsel sinir ağı.
- **CNN–GRU:** CNN özelliklerini GRU katmanı ile zamansal olarak işleyen hibrit model.

Öğrenme oranı, dropout ve SpecAugment veri artırma yöntemlerinin etkileri kontrollü deneylerle incelenmiştir. Ayrıca hata analizi için 5 doğru ve 5 yanlış test tahmini seçilmiş; Grad-CAM haritaları oluşturularak modellerin odaklandığı zaman-frekans bölgeleri görselleştirilmiştir.

## 2. Veri seti

UrbanSound8K, 8.732 ses kaydı ve 10 hazır fold içerir. Aynı kaynak kayıttan elde edilen ses parçalarının farklı kümelere dağılmasını önlemek için veri setinin hazır fold yapısı korunmuştur.

| ID | Sınıf | Türkçe karşılığı | Kayıt sayısı |
|---:|---|---|---:|
| 0 | air_conditioner | Klima | 1000 |
| 1 | car_horn | Araç kornası | 429 |
| 2 | children_playing | Oynayan çocuklar | 1000 |
| 3 | dog_bark | Köpek havlaması | 1000 |
| 4 | drilling | Matkap | 1000 |
| 5 | engine_idling | Rölantide çalışan motor | 1000 |
| 6 | gun_shot | Silah sesi | 374 |
| 7 | jackhammer | Hilti | 1000 |
| 8 | siren | Siren | 929 |
| 9 | street_music | Sokak müziği | 1000 |
| | **Toplam** | | **8732** |

Veri setinin özgün klasör yapısı aşağıdaki gibi olmalıdır:

```text
data/
└── UrbanSound8K/
    ├── audio/
    │   ├── fold1/
    │   ├── ...
    │   └── fold10/
    └── metadata/
        └── UrbanSound8K.csv
```

Ham WAV dosyaları ve metadata veri setinin kendi dağıtımından temin edilmelidir. Hazır özellik dosyası yoksa kod ile yeniden üretilebilir.

## 3. Ön işleme

| Parametre | Değer |
|---|---|
| Örnekleme hızı | 22050 Hz |
| Kanal sayısı | Mono |
| Ses uzunluğu | 4 saniye (kısa kayıtlara sıfır dolgu) |
| FFT pencere boyutu | 1024 |
| Hop length | 512 |
| Mel bandı | 64 |
| Mel spektrogram boyutu | 64 × 173 |
| MFCC | 40 katsayının ortalaması ve standart sapması (80 özellik) |

Mel spektrogramları her kaydın tepe değerine göre desibel ölçeğine dönüştürülür. MFCC ve Mel özellikleri, sınıf etiketleri, fold numaraları ve dosya isimleri `data/ozellikler.npz` içinde saklanır. Veri kümesine bağlı normalizasyon/ölçekleme parametreleri her turda yalnızca eğitim fold'larından hesaplanır.

## 4. Proje yapısı

```text
ses-proje/
├── data/
│   ├── UrbanSound8K/
│   └── ozellikler.npz
├── src/
│   ├── veri_kontrol.py
│   ├── veri_analizi.py
│   ├── ses_ozellikleri.py
│   ├── preprocessing.py
│   ├── ornek_spektrogramlar.py
│   ├── ozellik_cikar.py
│   ├── baseline_svm.py
│   ├── model.py
│   ├── model_gru.py
│   ├── train.py
│   ├── train_final.py
│   ├── train_gru.py
│   ├── evaluate.py
│   ├── cross_validate.py
│   ├── hata_analizi.py
│   └── gradcam_analizi.py
├── models/
│   ├── cnn_temel.pt
│   ├── ... (kontrollü deneylerin modelleri)
│   └── cv_final/
│       ├── fold_01/
│       ├── ...
│       └── fold_10/
├── results/
│   ├── ... (ara rapor ve kontrollü deney sonuçları)
│   ├── cv_final/
│   ├── hata_analizi/
│   └── gradcam/
├── requirements.txt
└── README.md
```

### Kod dosyalarının görevleri

| Dosya | Görev |
|---|---|
| `veri_kontrol.py` | Veri seti dosyalarının kontrolü |
| `veri_analizi.py`, `ses_ozellikleri.py` | Sınıf dağılımı, süre ve kayıt özelliklerinin analizi |
| `preprocessing.py`, `ornek_spektrogramlar.py` | Ön işleme ve örnek spektrogram görselleri |
| `ozellik_cikar.py` | Tüm seslerden MFCC ve Mel özelliklerinin çıkarılması |
| `baseline_svm.py` | Ara rapor SVM eğitimi ve değerlendirmesi |
| `model.py`, `model_gru.py` | CNN ve CNN–GRU mimarileri |
| `train.py`, `evaluate.py` | Ara rapor CNN eğitimi ve değerlendirmesi |
| `train_final.py`, `train_gru.py` | Kontrollü deneyler, early stopping ve SpecAugment |
| `cross_validate.py` | Üç modelin 10 fold üzerinden otomatik değerlendirmesi |
| `hata_analizi.py` | 5 doğru ve 5 yanlış örnek seçimi, spektrogram karşılaştırması |
| `gradcam_analizi.py` | CNN–GRU ile Grad-CAM haritalarının üretimi |

## 5. Kurulum

Deneyler Python 3.12.10, PyTorch 2.11.0+cu128 ve NVIDIA GeForce RTX 5060 Laptop GPU bulunan Windows ortamında gerçekleştirilmiştir. Temel bağımlılıklar PyTorch, NumPy, Librosa, scikit-learn, pandas, Matplotlib, tqdm, joblib ve SoundFile kütüphaneleridir.

Komutlar proje ana klasöründe (PowerShell) çalıştırılır. Hazır bir sanal ortam varsa tekrar oluşturmak gerekmez.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

GPU destekli PyTorch sürümleri ayrı paket kaynağı gerektirebilir. Kurulumda CUDA sürümlü PyTorch paketi bulunamazsa, PyTorch'un resmi kurulum seçicisi üzerinden donanıma uygun sürüm kurulmalı ve kalan bağımlılıklar buna göre yüklenmelidir. Farklı donanım ve kütüphane sürümleri eğitim sonuçlarını veya sürelerini etkileyebilir.

GPU ve bağımlılık kontrolü:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -m pip check
```

`requirements.txt` dosyası yoksa mevcut çalışan sanal ortamdan üretilebilir:

```powershell
python -m pip freeze | Out-File -Encoding utf8 requirements.txt
```

## 6. Çalıştırma sırası

**Mevcut sonuçları yeniden üretmek zorunda değilsiniz.** Teslimdeki deney çıktıları ve model dosyaları varsa doğrudan incelenebilir. Ara rapor sonuçlarının üzerine yazmamak için aşağıdaki hazırlık/eğitim adımları yalnızca ihtiyaç duyulduğunda çalıştırılmalıdır.

### 6.1. Veri kontrolü, analizi ve özellik çıkarımı

```powershell
python -u src/veri_kontrol.py
python -u src/veri_analizi.py
python -u src/ses_ozellikleri.py
python -u src/ornek_spektrogramlar.py
python -u src/ozellik_cikar.py
```

Özellikler dosyası hazırsa bu adımlar tekrar gerekli değildir.

### 6.2. Kontrollü deneyler (örnek)

```powershell
python -u src/train_final.py --isim yeni_cnn_lr_dusuk --lr 0.0003 --dropout 0.3 --epoch 30 --patience 7
python -u src/train_gru.py --isim yeni_gru_specaugment --lr 0.001 --dropout 0.3 --epoch 30 --patience 7 --augment
```

Her yeni deney için benzersiz bir isim kullanılmalıdır. Bu örnekler eski deneylerin üzerine yazmaz. İlk kontrol deneyleri fold 1–8 eğitim, fold 9 doğrulama ayrımı kullanılarak gerçekleştirilmiştir.

### 6.3. Nihai 10 fold değerlendirmesi

Sadece bir turu çalıştırmak için:

```powershell
python -u src/cross_validate.py --folds 1
```

Tüm turları otomatik çalıştırmak için:

```powershell
python -u src/cross_validate.py
```

Tamamlanmış turlar kayıtlı sonuç dosyaları mevcutsa atlanır; yarım kalan tur yeniden çalıştırılabilir. Tam bir yeni değerlendirme gerçekleştirmek için eski `models/cv_final` ve `results/cv_final` klasörlerini silmek yerine ayrı bir yedek konuma taşımak gerekir.

### 6.4. Hata analizi ve Grad-CAM

10 fold değerlendirmesinin tamamlanmış olması gerekir.

```powershell
python -u src/hata_analizi.py
python -u src/gradcam_analizi.py
```

Bu iki dosya modeli yeniden eğitmez; mevcut sonuçlar ve ilgili fold'un eğitilmiş CNN–GRU modeli üzerinden çalışır.

## 7. Deneysel yöntem

CNN, 32/64/128 kanallı üç evrişim bloğu, global average pooling ve sınıflandırma katmanından oluşur (94.410 eğitilebilir parametre). CNN–GRU, CNN bloklarından elde edilen özellik haritalarını 21 zaman adımlı bir dizi olarak GRU'ya aktarır; 64 gizli birim kullanır (303.050 eğitilebilir parametre).

Derin öğrenme modellerinde Adam, çapraz entropi kaybı, batch size 64, seed 42, maksimum 30 epoch ve patience 7 kullanılmıştır. Early stopping ve checkpoint kaydı en düşük doğrulama kaybına göre yapılır. SpecAugment yalnızca eğitim örneklerine uygulanır; maksimum frekans maskesi 8 Mel bandı, maksimum zaman maskesi 20 zaman adımıdır.

Her dış turda bir fold test, bir fold doğrulama ve kalan sekiz fold eğitim için ayrılır. Test fold'u 1 ise doğrulama fold'u 10; diğer durumlarda test fold'undan bir önceki fold doğrulamadır. SVM için dört C değeri, CNN için beş ve CNN–GRU için iki aday yapılandırma denenir. Derin öğrenme adaylarının en düşük doğrulama kaybı checkpoint'leri arasından doğrulama Macro F1 ile seçim yapılır; SVM'in C değeri de doğrulama Macro F1 ile seçilir. Seçilen modeller ilgili test fold'unda değerlendirilir.

### Kontrollü final deneyleri (tek doğrulama fold'u)

| Deney | Val Accuracy (%) | Val Macro F1 (%) |
|---|---:|---:|
| CNN referans | 72,43 | 74,55 |
| CNN düşük öğrenme oranı | 77,08 | 77,89 |
| CNN yüksek dropout | 74,39 | 76,66 |
| CNN dropout kapalı | 69,49 | 73,11 |
| CNN + SpecAugment | 76,59 | 79,20 |
| CNN–GRU referans | 74,63 | 76,30 |
| CNN–GRU + SpecAugment | 79,29 | 81,44 |

Bu tablo doğrulama sonuçlarını içermektedir; aşağıdaki nihai test metrikleriyle aynı değerlendirme değildir.

## 8. Nihai test sonuçları

10 dış test fold'unun aritmetik ortalaması ± örnek standart sapması (yüzde):

| Metrik | MFCC + SVM | CNN | CNN–GRU |
|---|---:|---:|---:|
| Accuracy | 65,11 ± 5,82 | 70,51 ± 5,32 | **72,39 ± 3,79** |
| Macro Precision | 67,55 ± 5,22 | 75,09 ± 4,29 | **75,30 ± 3,67** |
| Macro Recall | 66,35 ± 5,38 | 72,53 ± 5,61 | **74,90 ± 3,77** |
| Macro F1 | 65,73 ± 5,50 | 72,11 ± 5,19 | **73,95 ± 3,70** |

CNN–GRU, Macro F1 ortalamasında CNN'i 1,84; SVM'i ise 8,22 yüzde puan geçmiştir. Ayrıca Macro F1 standart sapması üç model arasında en düşük değerdedir. CNN–GRU 10 test fold'unun 7'sinde en yüksek Macro F1 değerini elde etmiştir.

CNN–GRU için birleştirilmiş test tahminlerinde 8.732 kaydın 6.308'i doğru, 2.424'ü yanlış sınıflandırılmıştır. Birleştirilmiş accuracy, fold ortalamasından farklı bir metriktir.

## 9. Analiz dosyaları

| Dosya / klasör | İçerik |
|---|---|
| `results/cv_final/ozet.csv` | Modellerin ortalama ve standart sapma değerleri |
| `results/cv_final/fold_sonuclari.csv` | Fold bazında sonuçlar ve seçilen yapılandırmalar |
| `results/cv_final/*_cm.png` | Birleştirilmiş karmaşıklık matrisleri |
| `results/cv_final/*_sinif_sonuclari.csv` | Birleştirilmiş sınıf bazında metrikler |
| `results/cv_final/fold_XX/*_tahminler.csv` | Her fold'un test tahminleri |
| `results/hata_analizi/secilen_ornekler.csv` | Seçilen 5 doğru ve 5 yanlış ses |
| `results/hata_analizi/cift_*.png` | Mel spektrogramı karşılaştırmaları |
| `results/gradcam/gradcam_sonuclari.csv` | Grad-CAM hedef sınıfları ve tanısal bilgiler |
| `results/gradcam/gradcam_cift_*.png` | Grad-CAM karşılaştırma görselleri |
| `results/gradcam/gradcam_haritalari.npz` | 15 hedef sınıfın normalize edilmiş haritaları |

Hata analizi, en yüksek mutlak yanlış tahmin sayısına sahip beş sınıfta en sık karışılan hedef sınıfa odaklanır. Her sınıf için doğru ve yanlış tahmin gruplarının güven skorlarının ortancasına yakın örnekler seçilir. Grad-CAM, CNN–GRU'nun son evrişim katmanında tahmin edilen sınıfı; yanlış örneklerde ek olarak gerçek sınıfı hedefler. Bu haritalar açıklamaya yardımcıdır, kesin nedensel kanıt değildir.

## 10. Sınırlılıklar ve yeniden üretilebilirlik

- İlk kontrollü deneylerde fold 9 doğrulama ve fold 10 ara rapor testi olarak daha önce kullanılmıştır. Nihai protokol tamamen bağımsız bir dış test veri seti olarak yorumlanmamalıdır.
- Tüm adaylar aynı tur içinde aynı eğitim/doğrulama ayrımını kullanır; ancak CNN ve CNN–GRU için denenmiş hiperparametre kombinasyonlarının sayısı farklıdır.
- Sonuçlar tek seed değerine dayanır. Fold'lar arasındaki standart sapma, seed kaynaklı belirsizlik veya güven aralığı değildir.
- Modeller arasındaki farkların istatistiksel anlamlılığı test edilmemiştir.
- Softmax skorları kalibre edilmiş doğruluk olasılıkları değildir; hata analizi örnekleri amaçlı seçilmiş olup rastgele temsili bir örneklem değildir.
- GPU ve CPU hesaplamaları arasında küçük sayısal farklılıklar oluşabilir; aynı seed ile dahi eğitimlerin tamamen aynı sonuçları vermesi garanti edilmez.

