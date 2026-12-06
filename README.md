# Uçak Yüzeylerinde Hasar Tespiti

Uçak yüzeylerindeki çatlak, boya kabarması ve korozyon bölgelerinin
klasik görüntü işleme yöntemleriyle tespiti.

**Ders:** YZM209 Sayısal Görüntü İşleme, Samsun Üniversitesi
**Dönem:** 2026-2027 Güz

## Kurulum

```powershell
git clone https://github.com/kubrabenli415-hub/ucak-yuzey-hasar-tespiti.git
cd ucak-yuzey-hasar-tespiti
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Veri Kümeleri

Veri dosyaları lisans ve boyut nedeniyle depoda yer almaz, `data/raw/` altına elle indirilir.

**SDNET2018** (beton çatlak, 56.092 alt görüntü, görüntü düzeyinde etiket)
- Kaynak: https://digitalcommons.usu.edu/all_datasets/48
- `SDNET2018.zip` dosyasını `data/raw/sdnet2018/icerik/` altına çıkarın.

**Crack500** (kaldırım çatlağı, piksel maskeli)
- Kaynak: https://github.com/fyangneil/pavement-crack-detection (README'deki Google Drive bağlantısı)
- `traincrop.zip`, `valcrop.zip` ve `testcrop.zip` dosyalarını `data/raw/crack500/CRACK500/` içine çıkarın.

**Uçak yüzeyi görüntüleri**
- Kaynak ve lisans bilgisi `docs/aircraft_sources.csv` içinde tutulacaktır.

## Eğitim/Test Ayrımı

Hazır listeler `data/splits/` altındadır.

| Veri kümesi | Yöntem | Eğitim | Doğrulama / Dev | Test |
|---|---|---|---|---|
| SDNET2018 | Kaynak fotoğraf bazlı, sınıf oranı korunarak (seed=42) | 44.914 | 2.245 (dev) | 11.178 |
| Crack500 | Yazarların resmi listeleri | 1.896 | 348 | 1.124 |

Ayrımı yeniden üretmek için:

```powershell
python src/make_splits_sdnet.py
python src/verify_crack500.py
```

## Betikler

| Betik | Görevi |
|---|---|
| `src/explore_datasets.py` | Veri kümelerini tarar, dosya sayısı ve boyut dağılımı |
| `src/make_splits_sdnet.py` | SDNET2018 eğitim/test ayrımı |
| `src/verify_crack500.py` | Crack500 listelerini doğrular, maske değerlerini gösterir |
| `src/make_sample_figures.py` | Rapor için örnek figürler (`docs/`) |
| `src/preprocess.py` | Ön işleme hattı (boyutlandırma, gri tonlama, gürültü azaltma, CLAHE) |
| `src/make_preprocess_figure.py` | Ön işleme adımlarının öncesi/sonrası figürü |
| `src/run_preprocess_batch.py` | Hattı örnek kümede toplu çalıştırıp kontrol eder |
| `src/inject_defects.py` | Sentetik hasar ekleme (çatlak, boya kabarması, korozyon) ve maske üretimi |
| `src/run_inject_demo.py` | Defect injection denemesi, örnek figürler ve metadata |

Veri kümeleri hakkında ayrıntılı notlar: `docs/dataset_notes.md`

## Durum

- [x] H1: Ortam kurulumu
- [x] H1: SDNET2018 ve Crack500 eğitim/test ayrımı
- [ ] H1: 40 gerçek uçak yüzeyi görüntüsü
- [x] H1: Ön işleme hattı
- [ ] H1: Defect injection ve 100 görüntülük test seti
- [ ] H2: Çatlak bölütleme
- [ ] H3: Doku analizi
- [ ] H4: Prototip ve değerlendirme
- H1 tamamlandı: 40 gerçek uçak görüntüsü (elle maskeli), 60 sentetik görüntü, 100'lük test seti. Ayrıntı: docs/dataset_notes.md bölüm 7.