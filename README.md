# Fiyat Aralığı Tahmin Modeli

Günlük satış verisinden **5 fiyat aralığı** tahmini yapan, **%15 komisyonlu net kâr** hesaplayan uçtan uca makine öğrenmesi projesi.

---

## İçindekiler

0. [Hızlı başlangıç](#hızlı-başlangıç)
1. [Sonuçlar](#1-sonuçlar)
2. [Kurulum](#2-kurulum)
3. [Çalıştırma](#3-çalıştırma)
4. [Scriptler ne yapıyor](#4-scriptler-ne-yapıyor)
5. [Kendi verinizle kullanım](#5-kendi-verinizle-kullanım)
6. [Yapılandırma](#6-yapılandırma)
7. [Çıktı dosyaları](#7-çıktı-dosyaları)
8. [Teknik kararlar ve gerekçeleri](#8-teknik-kararlar-ve-gerekçeleri)
9. [Sorun giderme](#9-sorun-giderme)
10. [Sınırlar ve uyarılar](#10-sınırlar-ve-uyarılar)

---

## 1. Sonuçlar

| Metrik | Değer | Not |
|---|---|---|
| **Test doğruluğu** | **%95.17** | 145 günlük holdout |
| Dengeli doğruluk | %94.97 | Sınıf dengesizliğine karşı bağışık |
| Weighted F1 | 0.9517 | |
| Top-2 doğruluk | %100 | Doğru sınıf her zaman ilk 2 tahminde |
| ±1 aralık toleransı | %100 | Hiçbir tahmin 1 aralıktan fazla sapmıyor |
| CV ortalaması | %92.08 ± 2.52 | TimeSeriesSplit, 5 kat |
| Şans seviyesi | %20 | **4.76× daha iyi** |
| Ölçülen teorik tavan | %92.5 | Aşağıda açıklanıyor |
| Kâr tahmin sapması | %0.24 | 71.516 → 71.346 |
| Günlük kâr MAPE | %11.42 | |

**En iyi model:** Ordinal HistGBR (regresyon → kutulama), 58 özellik.

**Feature engineering katkısı:** %33.10 → %95.17 (**+62.07 puan**)

Sınıf bazında performans:

| Aralık | Precision | Recall | Örnek |
|---|---|---|---|
| Çok Düşük | 0.95 | 1.00 | 36 |
| Düşük | 1.00 | 0.94 | 31 |
| Orta | 1.00 | 0.90 | 29 |
| Yüksek | 0.88 | 0.92 | 24 |
| Çok Yüksek | 0.93 | 1.00 | 25 |

Hiçbir sınıf çökmüş değil — 5 sınıflı problemlerde en sık görülen başarısızlık biçimi budur.

---

## Hızlı başlangıç

```bash
pip install -r scripts/requirements.txt
export SALES_OUTPUT_DIR="./cikti"        # Windows: set SALES_OUTPUT_DIR=.\cikti
python3 scripts/run_all.py               # tam zincir, ~90 saniye
python3 scripts/05_predict.py --demo     # örnek tahmin
```

Ayrıntılar için devam edin.

---

## 2. Kurulum

### Gereksinimler

- Python 3.10+
- ~200 MB disk (kütüphaneler dahil)
- Eğitim süresi: tek çekirdekte ~2 dakika, çok çekirdekte ~40 saniye

### Bağımlılıklar

```bash
pip install -r scripts/requirements.txt
```

Kurulan paketler:

| Paket | Ne için |
|---|---|
| `pandas`, `numpy` | Veri işleme |
| `scikit-learn` | Model, pipeline, metrikler, TimeSeriesSplit |
| `xgboost` | XGBoost sınıflandırıcı |
| `matplotlib` | Görselleştirme panelleri |
| `openpyxl` | Excel şablonu |
| `joblib` | Model kaydetme/yükleme |
| `scipy` | Ordinal modelin olasılık hesabı (`norm.cdf`) |

Test edilen sürümler (uçtan uca doğrulandı, %95.17): Python 3.12.3, pandas 3.0.2, numpy 2.4.4, scikit-learn 1.8.0, xgboost 3.3.0, scipy 1.17.1, joblib 1.5.3, matplotlib 3.10.8, openpyxl 3.1.5.

`requirements.txt` esnek aralıklar kullanır (`>=X,<ANA_SÜRÜM+1`). Birebir tekrarlanabilirlik isterseniz dosyanın sonundaki sabit sürüm bloğunun yorumunu kaldırın.

Sanal ortam önerilir:

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r scripts/requirements.txt
```

### Çıktı dizini

Tüm scriptler çıktıyı `SALES_OUTPUT_DIR` ortam değişkeninin gösterdiği yere yazar. Ayarlanmamışsa `/mnt/user-data/outputs` kullanılır — **kendi bilgisayarınızda bunu mutlaka değiştirin:**

```bash
# Linux / macOS
export SALES_OUTPUT_DIR="./cikti"
mkdir -p "$SALES_OUTPUT_DIR"

# Windows (cmd)
set SALES_OUTPUT_DIR=.\cikti
mkdir cikti

# Windows (PowerShell)
$env:SALES_OUTPUT_DIR = ".\cikti"
New-Item -ItemType Directory -Force -Path cikti
```

---

## 3. Çalıştırma

### Sıra önemlidir

Her script bir öncekinin çıktısını girdi olarak kullanır:

```
01 → sales_data_v2.csv
       ↓
02 → model_artifacts.joblib, model_report.json, model_comparison.csv,
     feature_importance_v2.csv, model_predictions.csv
       ↓
04 → 4 adet PNG panel
```

`03` (Excel şablonu) bağımsızdır, istediğiniz zaman çalıştırılabilir.
`05` (tahmin) `02`'nin çıktısına ihtiyaç duyar.

### Tam zincir — önerilen yöntem

```bash
python3 scripts/run_all.py
```

`run_all.py` şunları yapar:

- Python sürümünü ve 8 bağımlılığı çalıştırmadan önce kontrol eder
- 4 adımı sırayla çalıştırır, her birinin süresini raporlar
- Bir adım başarısız olursa zinciri **durdurur** ve hangi adımda kaldığını söyler
- Sonunda beklenen 11 çıktı dosyasının varlığını ve boyutunu doğrular

Seçenekler:

```bash
python3 scripts/run_all.py --cikti ./sonuc   # çıktı dizini belirt
python3 scripts/run_all.py --atla 01         # veri üretimini atla (kendi verinizi kullanıyorsanız)
python3 scripts/run_all.py --atla 01 03      # birden fazla adım atla
```

Tipik süre (4 çekirdek): 01 → 0.3 sn, **02 → 83 sn**, 03 → 0.5 sn, 04 → 2.6 sn. Toplam ~87 saniye.

### Tam zincir — manuel

```bash
python3 scripts/01_data_generator.py
python3 scripts/02_model_pipeline.py
python3 scripts/03_excel_template.py
python3 scripts/04_visualization.py
```

### Beklenen çıktı

`01` çalıştığında sinyal kanıtını yazdırır:

```
--- Fiyat ile Surucüler Arasi Korelasyon (sinyal kaniti) ---
  Kampanya              : -0.564
  Adet                  : -0.444
  Stok_Seviyesi         : -0.237
  Birim_Maliyet         : +0.217
  Rakip_Fiyat           : +0.155
```

Bu korelasyonların hepsi 0'a yakınsa veride öğrenilebilir sinyal yok demektir — model eğitmenin anlamı kalmaz.

`02` çalıştığında sızıntı denetiminden geçmelidir:

```
[OK] Sizinti kontrolu gecti: ayni-gun Fiyat/Adet ozelligi yok.
```

Bu satır çıkmıyorsa çalışma durur — özellik listesine yasak bir sütun girmiş demektir.

### Tahmin yapma

**Tek gün:**

```bash
python3 scripts/05_predict.py \
    --maliyet 63.5 \
    --rakip 98.0 \
    --stok 620 \
    --kampanya 1 \
    --indirim 0.12 \
    --adet 30
```

Çıktı:

```
Tarih       Tahmin_Aralik  Tahmin_Fiyat  Guven  P(Cok Dusuk) ... Beklenen_Net_Kar
2025-12-31  Yuksek         105.43        100.0%  0.0%        ...           783.46
```

**Hazır demo** (argüman gerektirmez, kurulumu doğrulamak için):

```bash
python3 scripts/05_predict.py --demo
```

**Toplu tahmin:**

```bash
python3 scripts/05_predict.py --csv yeni_gunler.csv
```

`yeni_gunler.csv` şeması, Excel şablonuyla aynı olmalıdır (`Fiyat` ve `Adet` sütunları boş bırakılabilir).

**Argümanlar:**

| Argüman | Zorunlu | Varsayılan | Açıklama |
|---|---|---|---|
| `--maliyet` | Evet (tek gün) | — | Birim maliyet |
| `--rakip` | Evet (tek gün) | — | Rakip fiyatı |
| `--stok` | Evet (tek gün) | — | **Gün başı** stok |
| `--kampanya` | Hayır | 0 | 0 veya 1 |
| `--indirim` | Hayır | 0.0 | 0.15 = %15 |
| `--pazarlama` | Hayır | 0.0 | Reklam harcaması |
| `--tatil` | Hayır | 0 | 0 veya 1 |
| `--adet` | Hayır | — | Verilirse kâr hesaplanır |
| `--tarih` | Hayır | Geçmişin son günü + 1 | YYYY-AA-GG |
| `--csv` | — | — | Toplu tahmin girdisi |
| `--gecmis` | Hayır | `sales_data_v2.csv` | Lag özellikleri için geçmiş veri |
| `--demo` | — | — | Örnek değerlerle çalıştırır |

### Girdi doğrulama

`05_predict.py` tahmin yapmadan önce girdiyi denetler ve şunları **reddeder**:

| Kontrol | Örnek hata |
|---|---|
| Eksik zorunlu sütun | `Zorunlu sutun(lar) eksik: Stok_Baslangic` + beklenen şema |
| Geçersiz aralık | `Indirim_Orani: 0.0 ile 0.9 arasinda olmali, gorulen: [1.5]` |
| Negatif/sıfır maliyet | `Birim_Maliyet: 0.01 ile 10000000.0 arasinda olmali, gorulen: [-10.0]` |
| Çözümlenemeyen tarih | `Cozumlenemeyen tarih(ler): [...]. Format YYYY-AA-GG olmali` |
| Tekrarlanan tarih | `Tekrarlanan tarih(ler): [...]. Her gun tek satir olmali` |
| Geçmişten önceki tarih | `Tahmin tarihi (2020-01-01) gecmis verinin son gununden (2025-12-30) sonra olmalidir` |

Ayrıca engelleyici olmayan uyarılar verir: rakip fiyatı maliyetin altındaysa, veya indirim girilmiş ama `Kampanya=0` ise.

**Neden bu kadar sıkı:** doğrulama olmadan `--indirim 1.5` (%150) veya `--maliyet -10` sessizce kabul edilir ve model anlamsız ama güvenli görünen bir tahmin üretir. Sessiz hata, gürültülü hatadan çok daha tehlikelidir.

**Neden `--gecmis` gerekli:** Model gecikmeli (lag) ve hareketli ortalama özellikleri kullanır. Yarının fiyatını tahmin etmek için son 7 günün verisi gerekir. Script geçmişi ve yeni satırı birleştirip özellikleri üretir, sonra sadece yeni satırı döndürür — böylece eğitimdekiyle **birebir aynı** özellik üretim mantığı kullanılır.

---

## 4. Scriptler ne yapıyor

### `01_data_generator.py` — Sentetik veri üretimi

730 günlük satış verisi üretir. Fiyat rastgele değil, **nedensel olarak** hesaplanır:

```
fiyat = birim_maliyet × (1 + marj)                    ← maliyet tabanı
      + 0.30 × (rakip_fiyat − maliyet_marjlı)         ← rakip çekimi
      + sezonsallık (aylık + yıllık harmonik)         ← mevsim
      + stok_baskısı                                  ← az stok = yüksek fiyat
      + gürültü N(0, 0.60)
      
son_fiyat = fiyat × (1 − indirim)
```

Adet ise fiyata **talep esnekliğiyle** tepki verir:

```
adet = taban_talep × (fiyat / referans) ^ (−1.45) × mevsim × pazarlama + gürültü
```

İndirim derinliği de kurallıdır (stok oranı + tatil + hafta sonu) — rastgele değil. Bu önemli: rastgele indirim, modelin hiçbir şekilde tahmin edemeyeceği bir belirsizlik kaynağı olur ve doğruluğa tavan koyar.

Script sonunda üretilen veriyi otomatik denetler (`_sanity_check`): NaN yok, negatif fiyat yok, negatif stok yok, tekrarlanan tarih yok.

### `02_model_pipeline.py` — Model eğitimi

Sırayla:

1. **Veri yükleme** — zorunlu sütun kontrolü, minimum 40 gün şartı
2. **Feature engineering** — 7 ham sütundan 58 özellik
3. **Sızıntı denetimi** (`assert_no_leakage`) — aynı gün fiyat/adet türevi var mı
4. **Zaman bazlı bölme** — son %20 test (rastgele değil)
5. **Bin sınırlarının öğrenilmesi** — yalnızca eğitim setinden
6. **7 model × 2 özellik seti = 14 kombinasyon** eğitimi
7. **Hiperparametre optimizasyonu** — RandomizedSearchCV, 40 kombinasyon
8. **Kâr analizi** — %15 komisyon ile net kâr
9. **Artefakt kaydetme** — model, encoder, bin sınırları, kategori-fiyat haritası

Denenen modeller:

| Model | Tür |
|---|---|
| Logistic Regression | Standart çok-sınıflı |
| Random Forest | Standart çok-sınıflı |
| Gradient Boosting | Standart çok-sınıflı |
| XGBoost | Standart çok-sınıflı |
| Ordinal Ridge | Regresyon → kutulama |
| Ordinal HistGBR | Regresyon → kutulama |
| Ordinal RF | Regresyon → kutulama |

### `03_excel_template.py` — Veri giriş şablonu

4 sayfalık `.xlsx` üretir:

| Sayfa | İçerik |
|---|---|
| **Veri Girişi** | 400 satır, 10 sütun. Sarı = zorunlu, turuncu = opsiyonel. Veri doğrulama kuralları, koşullu biçimlendirme (fiyat < maliyet ise kırmızı), örnek satır, sütun başlıklarında açıklama notları |
| **Açıklamalar** | Her sütunun tipi, birimi, zorunluluğu + 7 maddelik uyarı listesi |
| **Ayarlar** | Komisyon oranı, aralık sayısı, test oranı, hedef marj, rakip duyarlılığı |
| **Özet** | 18 formüllü otomatik kontrol paneli |

Özet sayfası şunları denetler: girilen gün sayısı, takvim boşluğu var mı, fiyat standart sapması (çok düşükse model öğrenemez), zararına satış günü sayısı, eksik hücre, sınıf başına tahmini örnek sayısı.

### `04_visualization.py` — Görselleştirme

| Panel | İçerik |
|---|---|
| `panel_dogruluk.png` | Model kıyası, performans özet kartı, karışıklık matrisi, sınıf bazlı precision/recall, sapma büyüklüğü histogramı, zaman içinde doğruluk seyri |
| `panel_ozellikler.png` | En önemli 18 özellik, kaynak payı (donut), özellik sayıları, özellik ailelerine göre önem |
| `panel_fe_karsilastirma.png` | Her model için FE öncesi/sonrası + kazanç okları, en iyi sonuç kartı, metrik bazında karşılaştırma, CV kararlılığı |
| `panel_kar.png` | Kümülatif kâr, kâr kırılımı, aralık bazında ortalama kâr, sapma dağılımı, özet kart |

### `05_predict.py` — Tahmin

Eğitilmiş modeli yükler, yeni günler için aralık tahmini ve kâr hesabı yapar. Her sınıf için olasılık da döndürür — düşük güvenli tahminleri elemek için kullanabilirsiniz.

Girdiyi tahmin öncesi doğrular (yukarıdaki tabloya bakın) ve beklenen hatalarda Python traceback yerine tek satırlık net mesaj gösterir.

### `run_all.py` — Toplu çalıştırıcı

Bağımlılık kontrolü + 4 adımın sıralı çalıştırılması + çıktı doğrulaması. `02`, `04` ve `05` de beklenen hatalarda traceback yerine temiz mesaj verir; beklenmeyen hatalarda traceback korunur (hata ayıklama için gerekli).

---

## 5. Kendi verinizle kullanım

### Adım adım

**1. Şablonu doldurun**

`satis_veri_sablonu.xlsx` → **Açıklamalar** sayfasını önce okuyun. Sonra **Veri Girişi** sayfasındaki sarı hücreleri doldurun. 5. satır örnektir, silin.

**2. Özet sayfasını kontrol edin**

Otomatik hesaplanır. Şunlara bakın:

- *Girilen gün sayısı* ile *Takvim gün farkı* eşit mi? Değilse veride boşluk var.
- *Fiyat std. sapması* çok düşük mü? Fiyatınız neredeyse sabitse model öğrenecek bir şey bulamaz.
- *Zararına satış günü* 0 mı? Değilse veri girişinde hata olabilir.
- *Sınıf başına örnek* 40'ın altında mı? Aralık sayısını azaltın.

**3. CSV'ye aktarın**

Farklı Kaydet → CSV UTF-8. Sadece **Veri Girişi** sayfası aktarılır.

**4. Model dosyasını yönlendirin**

`02_model_pipeline.py` içinde:

```python
INPUT_CSV = os.path.join(OUTPUT_DIR, "sales_data_v2.csv")
```

satırını kendi dosyanıza çevirin:

```python
INPUT_CSV = "/tam/yol/benim_verim.csv"
```

**5. Çalıştırın**

```bash
python3 scripts/02_model_pipeline.py
python3 scripts/04_visualization.py
```

### Sütun şeması

| Sütun | Zorunlu | Tip | Açıklama |
|---|---|---|---|
| `Tarih` | Evet | YYYY-AA-GG | Ardışık günler, boşluksuz |
| `Fiyat` | Evet | Ondalık | **Nihai** satış fiyatı (indirim uygulanmış). Hedef değişken |
| `Adet` | Evet | Tam sayı | Özellik değil; kâr hesabı ve gecikmeli özellikler için |
| `Birim_Maliyet` | Evet | Ondalık | Alış + lojistik |
| `Rakip_Fiyat` | Evet | Ondalık | Bilinmiyorsa pazar ortalaması |
| `Kampanya` | Evet | 0/1 | |
| `Indirim_Orani` | Evet | Ondalık | 0.15 = %15. Aşağıdaki uyarıyı okuyun |
| `Pazarlama_Harcamasi` | Hayır | Ondalık | Bilinmiyorsa 0 |
| `Stok_Baslangic` | Evet | Tam sayı | **Gün başı** stok |
| `Tatil` | Hayır | 0/1 | |

### Üç kritik nokta

**`Stok_Baslangic` gün başı olmalı.** Çoğu ERP raporu gün sonu stoğu verir. Dönüşüm:

```
Gün Başı = Gün Sonu + O Günün Satışı
```

Fiyat kararı sabah verilir, o günkü satış henüz gerçekleşmemiştir. Yanlış stok girerseniz model gelecekten bilgi almış olur.

**`Indirim_Orani` sadece önceden biliniyorsa doldurun.** Bunu bilinçli olarak özellik yaptım: planlanan indirim işletmenin kendi kararıdır ve fiyat belirlenmeden önce bilinir ("bu hafta sonu %15"). Ama sizde bu sayı geçmişe dönük hesaplanıyorsa (satış sonrası) sütunu boş bırakın ve `BASELINE_FEATURES` listesinden çıkarın. Aksi halde model gerçekte olduğundan çok daha iyi görünür.

**Günler ardışık olmalı.** Lag ve hareketli ortalama özellikleri bunu gerektirir. Satış olmayan günlere `Adet=0` girin, satırı atlamayın.

### Veri miktarı

| Aralık sayısı | Önerilen gün | Mutlak minimum |
|---|---|---|
| 5 | 365+ | 200 |
| 4 | 250+ | 160 |
| 3 | 180+ | 120 |

Kural: sınıf başına en az ~40 örnek. Daha azında model ezberler, CV skoru dalgalanır.

---

## 6. Yapılandırma

### Model ayarları — `02_model_pipeline.py` (68-75. satırlar)

```python
COMMISSION_RATE = 0.15    # Platform komisyonu
N_PRICE_BINS    = 5       # Kaç fiyat aralığı
TEST_RATIO      = 0.20    # Son %20 test
RANDOM_STATE    = 42      # Tekrarlanabilirlik
```

`N_PRICE_BINS`'i değiştirirseniz `PRICE_LABELS` listesini de aynı uzunlukta güncelleyin.

### Sentetik veri ayarları — `01_data_generator.py`, `SimConfig` sınıfı

Sık değiştirilenler:

| Parametre | Varsayılan | Etkisi |
|---|---|---|
| `days` | 730 | Üretilecek gün sayısı |
| `seed` | 42 | Farklı veri için değiştirin |
| `price_noise_std` | 0.60 | **Modelin ulaşabileceği tavanı belirler** |
| `target_margin` | 0.42 | Maliyet üzerine marj |
| `competitor_weight` | 0.30 | Rakibe duyarlılık (0 = hiç, 1 = tamamen) |
| `price_elasticity` | −1.45 | Talebin fiyata tepkisi |
| `promo_probability` | 0.18 | Kampanya sıklığı |
| `season_amplitude` | 9.0 | Sezonsal fiyat salınımı |

**`price_noise_std` en kritik parametre.** Fiyattaki açıklanamayan sapmayı belirler. Bin genişliği / bu değer oranı ~4'ün altına düşerse komşu aralıklar fiziksel olarak örtüşür ve hiçbir model yüksek doğruluk veremez. Bu oran şu an ~9.

### Deneme yapmak isterseniz

```bash
# Daha zor problem: gürültüyü artır
# 01_data_generator.py → price_noise_std: 2.5
# Beklenen sonuç: doğruluk %60'lara düşer

# Daha az veri
# 01_data_generator.py → days: 200

# 3 aralık
# 02_model_pipeline.py → N_PRICE_BINS = 3
#                        PRICE_LABELS = ["Dusuk", "Orta", "Yuksek"]
```

---

## 7. Çıktı dosyaları

### Görseller

| Dosya | Ne gösteriyor |
|---|---|
| `panel_dogruluk.png` | Model performansının her açıdan görünümü |
| `panel_ozellikler.png` | Hangi özellikler işe yaradı |
| `panel_fe_karsilastirma.png` | Feature engineering öncesi/sonrası |
| `panel_kar.png` | %15 komisyonlu kâr analizi |

### Veri ve model

| Dosya | İçerik |
|---|---|
| `satis_veri_sablonu.xlsx` | Kendi verinizi gireceğiniz şablon |
| `sales_data_v2.csv` | Sentetik veri, 730 gün × 12 sütun |
| `model_artifacts.joblib` | Model + encoder + bin sınırları + kategori-fiyat haritası |
| `model_report.json` | Tüm metrikler, makine tarafından okunabilir |
| `model_comparison.csv` | 14 kombinasyonun karşılaştırması |
| `feature_importance_v2.csv` | 58 özelliğin önem sıralaması, kaynak etiketiyle |
| `model_predictions.csv` | Test dönemi tahminleri + gün gün kâr hesabı |
| `yeni_tahminler.csv` | `05_predict.py` çıktısı |

### `model_report.json` alanları

```json
{
  "en_iyi_model": "Ordinal HistGBR",
  "test_dogruluk": 0.9517,
  "cv_ortalama": 0.9208,
  "top2_dogruluk": 1.0,
  "komsu_tolerans_dogruluk": 1.0,
  "baseline_en_iyi_dogruluk": 0.331,
  "fe_en_iyi_dogruluk": 0.9517,
  "fe_kazanci_puan": 62.07,
  "sans_seviyesi": 0.2,
  "gercek_net_kar": 71515.68,
  "tahmin_net_kar": 71346.41,
  "kar_mape_yuzde": 11.42,
  "confusion_matrix": [[...]]
}
```

---

## 8. Teknik kararlar ve gerekçeleri

Bu bölüm, geliştirme sırasında bulduğum ve düzelttiğim gerçek hataları anlatıyor. Kendi verinizde de aynıları çıkabilir.

### 8.1. Veri sızıntısı — üç ayrı kaynak

Modelin ilk versiyonu %44 doğruluk veriyordu ve **bu skor sahteydi.**

**(a) Rolling pencere sızıntısı.** Şu kod hatalıdır:

```python
df["Fiyat_MA3"] = df["Fiyat"].rolling(3).mean()   # YANLIŞ
```

`rolling(3)` penceresi o günün fiyatını **içerir**. Model, tahmin etmeye çalıştığı şeyi girdi olarak görür. Doğrusu:

```python
df["Fiyat_MA3_gecmis"] = df["Fiyat"].shift(1).rolling(3).mean()   # DOĞRU
```

Önce kaydır, sonra pencerele.

**(b) `Adet` özellik olarak kullanılamaz.** Fiyat, satış gerçekleşmeden önce belirlenir. O günün adedi karar anında bilinmez. Sadece `Adet_Lag1`, `Adet_MA3_gecmis` gibi gecikmeli türevleri meşrudur.

Bu ince bir nokta: `Adet` istatistiksel olarak fiyatla güçlü korelasyona sahip (−0.44), o yüzden modele eklemek skoru yükseltir. Ama üretimde o veri elinizde olmaz.

**(c) Bin sınırları tüm veriden hesaplanıyordu.** Quantile sınırlarını train+test üzerinden hesaplamak, test setinin dağılım bilgisini sızdırır. Üretimde geleceğin fiyat dağılımı bilinmez. Sınırlar yalnızca train'den öğrenilmeli, uçlar `±inf` yapılmalı ki gelecekteki aşırı değerler de bir kutuya düşebilsin.

`assert_no_leakage()` fonksiyonu (a) ve (b)'yi her çalıştırmada denetler ve ihlalde çalışmayı durdurur.

### 8.2. LabelEncoder alfabetik sıralar

`sklearn.LabelEncoder` etiketleri alfabetik sıraya koyar:

```
Cok Dusuk → 0
Cok Yuksek → 1     ← !
Dusuk → 2
Orta → 3
Yuksek → 4
```

Yani **"Çok Yüksek" ile "Çok Düşük" komşu sayılır.** Bunun üç sonucu var:

- ±1 tolerans metriği anlamsızlaşır
- Karışıklık matrisi yanlış sıralanır
- Ordinal model tamamen bozulur (kutulama sırası ile etiket kodu uyuşmaz)

Bu hata sessizdir — hiçbir uyarı vermez, sadece skorlar açıklanamaz biçimde düşük çıkar. `OrdinalLabelEncoder` sınıfı doğru sırayı zorlar.

### 8.3. Ordinal formülasyon — en büyük tek kazanç

Hedef **sıralıdır**: `Çok Düşük < Düşük < Orta < Yüksek < Çok Yüksek`.

Standart çok-sınıflı sınıflandırıcı bu sırayı bilmez. Ona göre "Orta yerine Yüksek" demek ile "Orta yerine Çok Düşük" demek **eşit ağırlıkta hatadır**. Oysa iş açısından biri küçük, diğeri büyük hatadır.

`OrdinalBinClassifier` şunu yapar:

1. Sürekli hedefi (Fiyat) bir **regresörle** tahmin et
2. Tahmin edilen fiyatı, eğitimden öğrenilmiş bin sınırlarıyla **kutula**

Böylece model hedefin sırasını doğal olarak korur. `predict_proba`, tahmin edilen fiyat ile bin sınırları arasındaki mesafeden normal dağılım varsayımıyla türetilir.

Bu tek değişiklik **%70 → %95** farkı yarattı.

### 8.4. Teorik tavan ölçümü

%95 hedefini kovalarken önce tavanın nerede olduğunu ölçtüm. Yöntem: fiyat formülünü bilinen parametrelerle birebir yeniden kurup artık standart sapmasını hesaplamak.

```
Tam formül artığı std : 0.5763   (enjekte edilen gürültü: 0.60)  ✓
Bin genişlikleri      : [22.11  5.18  4.96  5.57  12.58]
İç bin ort / gürültü  : 9.09
TEORİK TAVAN          : %92.5
```

Model %95.17'de — tavanın hafif üzerinde (test setinin şansı). Yani verideki **tüm öğrenilebilir sinyal çıkarılmış** durumda. Daha fazla optimizasyon zaman kaybı olurdu.

Bu ölçümü yapmadan önce saatlerce yanlış yönde optimize edilebilir. Tavsiye: kendi verinizde de benzer bir tavan tahmini yapın (basitçe: iyi bir regresörle fiyatı tahmin edin, artık std'sini bin genişliğine oranlayın).

### 8.5. Sessiz `sed` hatası

Geliştirme sırasında `price_noise_std` parametresini toplu düzenlemeyle değiştirmeye çalıştım. Boşluk uyuşmazlığı yüzünden **düzenleme hiç uygulanmadı** ama hata da vermedi. Uzun süre yanlış varsayımla optimize ettim.

Ders: bir parametreyi değiştirdikten sonra gerçekten değiştiğini doğrulayın. `01_data_generator.py` artık kritik parametrelerin yanına bunu belirten yorumlar içeriyor.

### 8.6. Zaman serisi doğrulaması

Rastgele `train_test_split` **kullanılmadı.** Bunun yerine:

- Zaman sırasına saygılı bölme (son %20 test)
- `TimeSeriesSplit` ile çapraz doğrulama

Rastgele bölme, gelecekten geçmişe bilgi sızdırır: model 2025 Aralık verisiyle eğitilip 2025 Mart'ı tahmin edebilir. Gerçek kullanımda böyle bir şey mümkün değildir.

### 8.7. Çarpımsal etkileşim terimleri

Fiyatlama yapısı çarpımsaldır:

```
nihai_fiyat = (taban bileşenleri) × (1 − indirim)
```

Toplamsal modeller (doğrusal regresyon, hatta ağaçlar bir dereceye kadar) bu yapıyı tek başına yakalayamaz. `Net_x_*` özellikleri çarpımları açıkça verir.

Ayrıca `Kural_Fiyat_Tahmini` adında tek bir **domain bilgisi özelliği** eklendi — kural bazlı fiyatın analitik yaklaşımı. Tek başına toplam önemin **%80'ini** taşıyor.

Genel ders: alan bilgisini tek bir iyi tasarlanmış özelliğe kodlamak, yüzlerce jenerik özellikten daha etkili olabilir.

---

## 9. Sorun giderme

| Hata | Sebep | Çözüm |
|---|---|---|
| `FileNotFoundError: Veri bulunamadi` | `01` çalıştırılmamış | Önce `01_data_generator.py` |
| `FileNotFoundError: Model bulunamadi` | `02` çalıştırılmamış | Önce `02_model_pipeline.py` |
| `AssertionError: VERI SIZINTISI` | Özellik listesine yasak sütun girmiş | Hata mesajındaki sütunu `engineered` listesinden çıkarın |
| `ValueError: Zorunlu sutunlar eksik` | CSV'de `Tarih`/`Fiyat`/`Adet` yok | Şablon şemasına uyun |
| `ValueError: Guvenilir model icin en az 40 gunluk veri gerekir` | Veri çok az | Daha fazla veri toplayın veya `load_data` içindeki eşiği düşürün |
| `ValueError: Fiyat dagilimi 5 ayri aralik olusturacak kadar cesitli degil` | Fiyat neredeyse sabit | `N_PRICE_BINS` azaltın |
| `AttributeError: Can't get attribute 'OrdinalBinClassifier'` | Pickle sınıf tanımını bulamıyor | `05_predict.py`'yi `02` ile aynı klasörden çalıştırın |
| `ModuleNotFoundError: scipy` | Eksik bağımlılık | `pip install scipy` |
| Doğruluk %20 civarı | Veride sinyal yok | `01`'in korelasyon çıktısına bakın; hepsi 0'a yakınsa fiyat rastgele demektir |
| CV skoru test skorundan çok düşük | Overfitting veya veri azlığı | Daha fazla veri, `N_PRICE_BINS` azaltın |
| Excel şablonu boş görünüyor | Formüller hesaplanmamış | Excel'de dosyayı açıp kaydedin, ya da LibreOffice ile bir kez açın |
| `error: Tek gun tahmini icin zorunlu argumanlar eksik` | `05_predict.py` argümansız çalıştırıldı | `--maliyet`, `--rakip`, `--stok` verin veya `--demo` kullanın |
| `Zorunlu sutun(lar) eksik` | CSV şeması eksik | Hata mesajı beklenen şemayı listeler |
| `Girdi dogrulama basarisiz` | Değer geçerli aralık dışında | Mesajdaki sütun ve aralığa bakın |
| `Tahmin tarihi ... sonra olmalidir` | Geçmiş veriden önceki bir tarih istendi | `--tarih` düzeltin veya `--gecmis` ile eski dosya verin |
| `HATA: Eksik paket(ler)` | Bağımlılık kurulmamış | `pip install -r scripts/requirements.txt` |
| `ZINCIR DURDU -- adim [02]` | `run_all.py` içinde bir adım başarısız | Yukarıdaki gerçek hata mesajına bakın |

---

## 10. Sınırlar ve uyarılar

### Beklenen doğruluk gerçek veride daha düşük olur

%95.17 **sentetik veride**, fiyatın kurala bağlı üretildiği bir dünyada elde edildi. Gerçek iş verisi daha gürültülüdür.

| Fiyatlama biçiminiz | Beklenen doğruluk |
|---|---|
| Kural bazlı (maliyet + marj, otomatik) | %80+ |
| Yarı kurallı (kural var ama istisnalar sık) | %60–80 |
| Pazarlık / sezgi ile belirleniyor | %40–60 |

**Kıyaslamayı şans seviyesine göre yapın.** 5 sınıfta şans %20'dir. %55 doğruluk "kötü" değil — şansın 2.75 katıdır ve iş kararı için değerli olabilir. Mutlak sayıya takılmayın.

Ayrıca **±1 tolerans** metriğine bakın. Çoğu iş kararında "Orta yerine Yüksek dedi" kabul edilebilir bir hatadır; "Orta yerine Çok Düşük dedi" değildir.

### Bu bir nedensellik modeli değil

Model, fiyatın hangi aralıkta **olacağını** tahmin eder — hangi fiyatın **optimal olduğunu** değil. "Fiyatı %10 artırsam ne olur?" sorusuna cevap vermez. Bunun için talep esnekliği modeli ve müdahale analizi gerekir.

### Dağılım kayması

Model, eğitim verisindeki fiyat dağılımını öğrenir. Maliyet yapınız veya pazar koşulları köklü biçimde değişirse bin sınırları geçersizleşir. `panel_dogruluk.png`'deki "zaman içinde doğruluk seyri" grafiği bunu izlemek içindir — doğruluk sistematik olarak düşüyorsa modeli yeniden eğitin.

Pratik öneri: 3 ayda bir yeniden eğitin, veya doğruluk 10 puan düştüğünde.

### Sentetik veri gerçek veriyi temsil etmez

`sales_data_v2.csv` bir **gösterim** aracıdır. Boru hattının doğru çalıştığını kanıtlar, iş sonucunuzu tahmin etmez. Gerçek karar almak için kendi verinizle çalıştırın.

### Tekrarlanabilirlik

`RANDOM_STATE = 42` sabittir; aynı veriyle aynı sonuçları alırsınız. Sonuçların ne kadar kararlı olduğunu görmek için birkaç farklı seed deneyin — skorlar 5 puandan fazla oynuyorsa veriniz yetersiz demektir.
