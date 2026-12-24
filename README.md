# Uçak Yüzeylerinde Çatlak, Boya Kaybı ve Korozyon Bölgelerinin Görüntü İşleme ile Tespiti

**Ders:** YZM209 Sayısal Görüntü İşleme, Samsun Üniversitesi, 2026-2027 Güz
**Hazırlayan:** Kübra Benli

Uçak yüzeyi fotoğraflarında çatlak, korozyon ve boya kaybı (paint-off) bölgelerini bulan bir ön tarama prototipi ve bunun ölçüm çalışması.

> **Uyarı:** Bu proje bir **ön tarama** denemesidir. Gerçek uçak bakım/denetim kararı için kullanılamaz. Şüpheli bölgeleri insan uzmana işaret etmek üzere tasarlanmıştır.

## Ne yapıyor?

Bir uçak yüzeyi fotoğrafı için prototip (`src/prototip.py`) üç çıktı üretir:

1. **Çatlak maskesi** (piksel düzeyi): Crack500'de eğitilip uçak görüntüleriyle ince ayar yapılmış U-Net (ResNet34).
2. **Bölge kutuları** (çatlak, korozyon, boya kaybı): YOLOv8s.
3. **Hasar türü özeti**: ResNet50 öznitelikleri + lojistik regresyon (H3), görüntüyü karolara bölerek.

Çıktı: işaretli görüntü ve özet rapor (işaretli alan, bölge sayısı, yaklaşık uzunluk ve genişlik; hepsi **piksel** cinsinden, gerçek boyut değildir).

Prototip **yüzeye yakın çekilmiş** fotoğraflar için tasarlandı. Uçağın tamamını gösteren uzak çekimlerde ve darbe/çukur gibi diğer hasarlarda güvenilir değildir.

## Sonuçlar (özet)

Her yöntem ölçümden önce dondurulup test üzerinde yalnızca bir kez ölçüldü. **F1 tol**, tahminin gerçek çatlağın 2 piksel çevresinde olmasını da doğru sayan toleranslı F1'dir (ince çatlak etiketleri 1-2 piksel kayık olabildiği için). Tolerans içermeyen F1 ve IoU daha katıdır. Proje hedefleri tolerans içermeyen ölçülerle tanımlandı.

| Ölçüm | Yöntem | Sonuç |
|---|---|---|
| Crack500 test (1124 görüntü) | Klasik hat (ridge) | F1 0,256; IoU 0,147; F1 tol 0,299 |
| Crack500 test (1124 görüntü) | U-Net (ResNet34) | **F1 0,743; IoU 0,591**; F1 tol 0,814 |
| Uçak test (100 görüntü; 13'ü çatlaklı gerçek) | Klasik (yeni hat) | F1 0,175; F1 tol 0,284 |
| | U-Net sıfır-atış | F1 0,041; F1 tol 0,064 |
| | U-Net ince ayar, 14 görüntü (`ft`) | F1 0,259; F1 tol 0,377 |
| | U-Net ince ayar, 34 görüntü (`ft34`, varsayılan) | F1 0,211; F1 tol 0,312 |
| H3 sınıflandırma (4 sınıf, gruplu CV) | Doku+renk SVM | doğruluk 0,741 |
| | ResNet50 + lojistik regresyon | doğruluk 0,859 (%95 GA 0,840–0,875); makro-F1 0,840 |
| Bölge tespiti (YOLOv8s, 5 kat gruplu CV) | AP50 | çatlak 0,80; boya kaybı 0,64; korozyon 0,48 |
| | YOLOv5su ve YOLO11s (aynı 5 kat, aynı tarif, ayarsız) | AP50 çatlak 0,78 / 0,78; boya kaybı 0,63 / 0,60; korozyon 0,46 / 0,47. YOLOv8s ile anlamlı fark yok (fark < katlar arası std) |
| Uçak test, görüntü düzeyi çatlak var/yok (13 çatlaklı, 27 çatlaksız gerçek görüntü) | U-Net ince ayar (`ft34`) | 8/13 yakalandı; 7/27 yanlış alarm |
| | YOLO ("crack" kutusu, güven ≥ 0,25) | 11/13 yakalandı; 4/27 yanlış alarm |
| | U-Net VEYA YOLO (ölçümden önce sabitlenen kural) | 12/13 yakalandı; 9/27 yanlış alarm |
| Prototip süresi (CPU) | Hızlı seçenek (`--hizli`) | ortalama 1,89 sn (100 görüntü; 35'i > 2 sn). Ölçüm: Intel Core i3-10110U (2 çekirdek), ekran kartı yok |
| Prototip süresi (CPU) | Klasik mod (`--klasik`) | ortalama 0,32 sn (50 görüntü, ayar kümesi; hiçbiri > 2 sn). Doğruluğu U-Net'ten düşük (uçak testi F1 0,175, 2 px toleranslı 0,284) |
| | Varsayılan akış | ortalama 4,21 sn, medyan 4,27 sn, en kısa 2,50 sn, en uzun 5,31 sn (100 görüntü; 100'ü de > 2 sn). Ölçüm: Intel Core i3-10110U (2 çekirdek), ekran kartı yok |

**Dürüst değerlendirme**
- Crack500 hedefi (F1 ≥ 0,65; IoU ≥ 0,50) U-Net ile sağlandı, klasik hatla sağlanmadı.
- Uçak testinde F1 ≥ 0,60 hedefi **hiçbir yöntemle sağlanamadı**. Crack500 (yol/beton) ile uçak yüzeyi arasında alan kayması var; ince ayar iyileştirdi ama yetmedi.
- Uçak testindeki yöntem farkları istatistiksel olarak anlamlı değil (güven aralıkları örtüşüyor, yalnızca 13 çatlaklı gerçek görüntü). `ft34`'ün `ft`'den iyi olduğu söylenemez. Son model testten önce `ft34` olarak belirlendiği için test sonucuna bakılarak değiştirilmedi.
- Klasik + U-Net hibriti çapraz doğrulamada denendi, U-Net'ten iyi çıkmadığı için kullanılmadı (yalnızca iki basit birleştirme denendi).
- H3 hedefi (≥ %85) nokta tahminiyle sağlandı, güven aralığının alt sınırı 0,840.
- YOLO'nun kutu doğruluğu uçak test kümesinde **ölçülmedi** (test kümesinde kutu etiketi yok); AP50 sayıları kaynak veri kümeleri üzerindeki çapraz doğrulamadan gelir. Korozyon kutuları yalnızca bir, boya kaybı kutuları yalnızca diğer kaynaktan geldiği için sınıf ile veri kümesi stili karışabilir. Uçak test görüntülerinde yalnızca görüntü düzeyinde (çatlak var/yok) ölçüldü: YOLO bu 40 görüntüde U-Net'ten iyi göründü (11/13 ve 4/27 yanlış alarm; U-Net 8/13 ve 7/27), ancak güven aralıkları geniş ve örtüşüyor, YOLO'nun eğitim verisi test görüntüleriyle aynı kaynaklardan geldiği için benzerlik avantajı olabilir. "U-Net VEYA YOLO" birleşimi yanlış alarmı artırdı (9/27) ve kullanılmadı.
- YOLO sürümleri (v8s, v5su, 11s) aynı katlarda karşılaştırıldı, anlamlı fark gözlenmedi; YOLOv8s'nin seçimi karşılaştırmadan önce yapılmıştı. `yolov5su`, Ultralytics'in YOLOv8 başlığıyla yeniden uyguladığı YOLOv5'tir.
- Süre hedefi (< 2 sn) yalnızca hızlı seçenekte ve ortalamada sağlandı.

Ayrıntılı tablolar `results/` altındaki CSV dosyalarındadır.

**Terminoloji:** Proje başlığındaki "boya kabarması" için elimizdeki veri kümelerinde "paint-off" (boya kaybı / dökülmesi) sınıfı bulunuyor. Depoda bu sınıf "boya kaybı (paint-off)" olarak anılır.

## Kurulum

```powershell
git clone https://github.com/kubrabenli415-hub/ucak-yuzey-hasar-tespiti.git
cd ucak-yuzey-hasar-tespiti
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` çalışılan sürümleri içerir (Python 3.x, Windows). Tam dondurulmuş liste: `requirements-lock.txt`.

## Veri ve model dosyaları (depoda yok)

Boyut ve lisans nedeniyle veri ve eğitilmiş ağırlıklar depoya konmadı.

**Model dosyaları** (`models/` altına koyun, toplam yaklaşık 316 MB): **https://drive.google.com/drive/folders/1Xy3zNhvclxGazfCurFEUEsrcyLhB160P?usp=sharing**

| Dosya | Boyut | Ne için |
|---|---|---|
| `unet_crack500_best.pt` | ~98 MB | Crack500'de eğitilmiş U-Net |
| `unet_ucak_ft.pt` | ~98 MB | 14 uçak görüntüsüyle ince ayar (hızlı seçenek) |
| `unet_ucak_ft34.pt` | ~98 MB | 34 uçak görüntüsüyle ince ayar (varsayılan) |
| `yolo_hasar_son.pt` | ~22 MB | YOLOv8s bölge tespiti (test fotoğraflarıyla aynı gruplar çıkarılarak eğitildi) |
| `h3_resnet50_lojistik.joblib` | ~83 KB | H3 sınıflandırıcı (depoda var) |

**Veri kümeleri** (`data/raw/` altına elle indirilir):
- **SDNET2018** (beton çatlak): https://digitalcommons.usu.edu/all_datasets/48
- **Crack500** (kaldırım çatlağı, piksel maskeli): https://github.com/fyangneil/pavement-crack-detection
- **Uçak yüzeyi görüntüleri:** Roboflow Universe'teki açık veri kümeleri; kaynak ve lisans bilgisi `docs/aircraft_sources.csv` içindedir. Ayrıca elle maskelenmiş uçak görüntüleri ve 100 görüntülük test seti (40 gerçek + 60 sentetik) vardır; ayrıntı için `docs/dataset_notes.md`.

Kaggle GPU'sunda çalıştırılan eğitimler (U-Net Crack500 eğitimi, uçak ince ayarı, YOLO çapraz doğrulama ve son model) için notebook dosyaları `notebooks/` altındadır.

## Prototipi çalıştırma

Modeller `models/` altında olmalıdır.

```powershell
python src\prototip.py <görüntü>                    # tek görüntü
python src\prototip.py <klasör> --en-fazla 5        # klasörden ilk 5 görüntü
python src\prototip.py <görüntü> --hizli            # hızlı seçenek (ft modeli, hasar türü özeti yok)
python src\prototip.py <görüntü> --klasik   # klasik mod (derin öğrenme yok, çok hızlı, doğruluğu daha düşük)
python src\prototip.py --arayuz                     # tarayıcıda görüntü yükleme arayüzü (Gradio)
```

Çıktılar `results/prototip/` altına yazılır (`*_sonuc.png`, `*_rapor.txt`).

## Deneyleri yeniden üretme

```powershell
python src\test_crack500.py            # Crack500 val ve test, dondurulmuş klasik hat (U-Net seçeneği için --help)
python src\ucak_olcum.py               # uçak testinde tüm yöntemler, results/h2_ucak_olcum.csv
python src\unet_crack.py --help        # U-Net: ince ayar (--ince-ayar), çapraz doğrulama (--cv)
python src\h3_doku.py --help           # H3: kırpıntılar, sınıflandırma, YOLO veri hazırlığı (--yolo-hazirla)
```

Ağır eğitimler (U-Net, YOLO) GPU gerektirir; CPU'da yavaştır.

## Dosya haritası

| Klasör / dosya | Görevi |
|---|---|
| `src/prototip.py` | H4 prototipi (komut satırı ve Gradio arayüzü) |
| `src/unet_crack.py` | U-Net (ResNet34) ile çatlak maskesi, ince ayar, çapraz doğrulama |
| `src/h3_doku.py` | H3 doku/renk ve ResNet50 sınıflandırma, YOLO veri hazırlığı |
| `src/ucak_olcum.py` | Uçak test setinde ölçüm ve çapraz doğrulama sonuçları |
| `src/test_crack500.py` | Crack500 val ve test ölçümü |
| `src/ridge_crack.py`, `morph_crack.py`, `hybrid_crack.py`, `baseline_canny.py`, `tune_canny.py` | Klasik çatlak hatları (ridge, black-hat, hibrit, Canny) ve ayarları |
| `src/metrics.py` | Kesinlik, duyarlılık, F1, IoU |
| `src/preprocess.py`, `run_preprocess_batch.py`, `make_preprocess_figure.py` | Ön işleme hattı (boyutlandırma, gri, gürültü azaltma, CLAHE) |
| `src/inject_defects.py`, `run_inject_demo.py`, `make_synthetic_set.py` | Sentetik hasar ekleme ve 60 görüntülük sentetik küme |
| `src/make_test_set.py`, `draw_masks.py`, `check_masks.py` | 100 görüntülük test seti, elle maske çizimi ve kontrolü |
| `src/import_aircraft.py`, `list_aircraft_candidates.py`, `list_clean_candidates.py`, `copy_from_preview.py`, `copy_clean.py`, `make_incoming_sheet.py`, `compare_pairs.py`, `dev_incele.py` | Uçak görüntüsü aday seçimi, aktarma, kontrol |
| `src/explore_datasets.py`, `make_splits_sdnet.py`, `verify_crack500.py`, `make_sample_figures.py` | Veri keşfi, ayrımlar, örnek figürler |
| `results/` | Ölçüm CSV'leri (`h2_*`, `h3_*`) |
| `docs/` | Figürler, `aircraft_sources.csv`, `dataset_notes.md` |
| `models/` | Eğitilmiş ağırlıklar (`.pt` dosyaları depoda yok) |
| `notebooks/` | Kaggle eğitim notebook'ları |

## Sınırlamalar

- Gerçek uçak görüntüsü azdır (testte 13 çatlaklı görüntü); sonuçlar kesin değil, güven aralıkları geniştir.
- Uçak çatlaklarında alan kayması vardır (modeller yol/beton verisiyle eğitildi).
- Kaynak veri kümelerinde etiket kalitesi değişkendir (panel derzi, boya sıyrığı vb. "çatlak" etiketli olabiliyor); aday görüntülerin yaklaşık %40'ı kullanılabildi.
- Aynı sahnenin farklı açılardan çekimi dHash ile yakalanamıyor; sahne grupları elle denetlendi.
- Sentetik hasarlı görüntüler gerçekçilikten uzaktır; ana sonuçlar gerçek görüntüler üzerinden verilir.
- Uzunluk ve genişlik değerleri piksel cinsindendir, gerçek boyut (mm) değildir.
- Prototip, U-Net maskesi boşken YOLO kutusu varsa "temiz" demez ("YOLO: HASAR SUPHESI" yazar); "BELIRGIN HASAR BULUNAMADI" yazması da görüntünün hasarsız olduğunu kanıtlamaz. Yine de hata yapabilir: yanlış yerde alarm verebilir veya gerçek çatlağı kaçırabilir.

## Lisans ve atıflar

- Bu depodaki kod akademik bir ders projesidir.
- **Ultralytics (YOLOv8)** AGPL-3.0 lisanslıdır; kullanan veya dağıtan kişi lisans koşullarına uymalıdır.
- Veri kümelerinin lisansları kaynaklarına bağlıdır: SDNET2018 ve Crack500 için kaynak sayfalarına, uçak verisi için `docs/aircraft_sources.csv` içindeki satırlara bakın. Roboflow Universe veri kümelerinin her biri kendi lisansıyla yayımlanmıştır.

## Durum

- [x] H1: Veri hazırlama (40 gerçek + 60 sentetik görüntü, 100 görüntülük test seti)
- [x] H2: Çatlak bölütleme (Crack500 hedefi U-Net ile sağlandı; uçak testinde F1 hedefi sağlanamadı)
- [x] H3: Hasar türü sınıflandırma (nokta tahminiyle ≥ %85) ve bölge tespiti
- [~] H4: Prototip çalışıyor; uçak testinde F1 ≥ 0,60 sağlanamadı, süre < 2 sn yalnızca hızlı seçenekte ve ortalamada sağlandı