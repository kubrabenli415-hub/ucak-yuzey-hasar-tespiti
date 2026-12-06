# Veri Kümesi Notları

## 1. SDNET2018

- **Kaynak:** Utah State University, Maguire, Dorafshan ve Thomas (2018), DOI: 10.15142/T3TD19
- **Makale:** Dorafshan, Thomas ve Maguire, Data in Brief 21 (2018) 1664-1668, DOI: 10.1016/j.dib.2018.11.015
- **Lisans:** Makale CC BY 4.0. Veri kümesi akademik amaçlar için serbestçe erişilebilir. Atıf yapılacak.
- **İçerik:** 56.092 alt görüntü (256x256), 230 kaynak fotoğraftan üretilmiş. Üç yüzey türü: köprü tabliyesi (D), kaldırım (P), duvar (W).
- **Etiket:** Yalnızca görüntü düzeyinde (çatlaklı/çatlaksız), piksel maskesi yok. Klasör adlarından çıkarıldı (CD, UD, CP, UP, CW, UW).
- **Genel sınıf dağılımı:** 8.484 çatlaklı, 47.608 çatlaksız (çatlaklı oranı yaklaşık %15,1).

### Ayrım yöntemi

- Alt görüntüler aynı fotoğraftan geldiği için rastgele ayırma veri sızıntısına yol açar. Bu yüzden kaynak fotoğraf (grup) bazında ayrıldı.
- Yöntem: StratifiedGroupKFold (5 katın ilki, yaklaşık %80/%20), sınıf oranı korunarak, random_state=42.
- Sızıntı kontrolü: eğitim ve testte ortak kaynak fotoğraf yok (betikte doğrulandı).
- Geliştirme (dev) alt kümesi: eğitim kümesinden yüzey ve etiket oranı korunarak %5 örneklendi (parametre ayarı için).
- Betik: src/make_splits_sdnet.py
- Listeler: data/splits/sdnet2018_train.csv, sdnet2018_test.csv, sdnet2018_dev.csv

| Küme | Görüntü | Kaynak fotoğraf | Çatlaklı oranı |
|---|---|---|---|
| Eğitim | 44.914 | 184 | %15,3 |
| Test | 11.178 | 46 | %14,6 |
| Dev (eğitimin alt kümesi) | 2.245 | 184 | %15,2 |

Yüzey türü ve etikete göre dağılım (çatlaksız / çatlaklı):

| Yüzey | Eğitim | Test |
|---|---|---|
| Köprü tabliyesi (D) | 8.967 / 1.629 | 2.628 / 396 |
| Kaldırım (P) | 16.954 / 1.998 | 4.772 / 610 |
| Duvar (W) | 12.138 / 3.228 | 2.149 / 623 |

## 2. Crack500

- **Kaynak:** Yang vd., "Feature Pyramid and Hierarchical Boosting Network for Pavement Crack Detection", IEEE Transactions on Intelligent Transportation Systems, 2019. Ek atıf: Zhang vd., ICIP 2016.
- **İndirme:** Yazarların GitHub deposundaki (fyangneil/pavement-crack-detection) Google Drive bağlantısı, "pavement crack datasets" zip'i.
- **Kullanılan sürüm:** Kırpılmış yamalar (traincrop, valcrop, testcrop).
- **Ayrım:** Yazarların resmi listeleri kullanıldı: eğitim 1.896, doğrulama 348, test 1.124 (toplam 3.368 görüntü + maske çifti). Doğrulamada eksik dosya yok.
- **Maske:** Tek kanallı, ikili. Değerler 0 ve 255: arka plan 0, çatlak 255. ... Kodda `preprocess_mask` fonksiyonu `mask > 0` kuralıyla ikili (0/1) hâle getirir.
- **Boyut:** Örneklenen görüntülerin çoğu 640x360 (genişlik x yükseklik), az sayıda 360x640 ve 648x484 var. Ön işlemede en uzun kenar 640 pikselle sınırlanır (büyütme yok), bu yüzden 648x484 gibi yamalar hafifçe küçülür, diğerleri değişmez.
- Betik: src/verify_crack500.py
- Listeler: data/splits/crack500_train.txt, crack500_val.txt, crack500_test.txt

## 3. Uçak yüzeyi görüntüleri

(Henüz toplanmadı. Kaynak ve lisans bilgisi docs/aircraft_sources.csv içinde tutulacak.)


## 4. Gözlemler

Aşağıdaki gözlemler `docs/ornek_sdnet2018.png` ve `docs/ornek_crack500.png` figürlerindeki rastgele seçilmiş (seed=42) örneklere dayanır, genel bir iddia değildir.

### Crack500
- Maskeler çatlak izini iyi örtüyor, bindirmede kırmızı çizgi çatlağın üzerine oturuyor.
- Çatlak kalınlığı örnekler arasında belirgin farklılık gösteriyor (kalın ve düzensiz çatlaktan ince çizgiye kadar).
- Asfalt zemin iri taneli ve yüksek kontrastlı, kenar tabanlı yöntemlerde doku kaynaklı yanlış alarm riski var.
- Yama boyutları tek tip değil (çoğu 640x360, bir kısmı dikey 360x640), ön işlemede sabit boyuta getirilmesi gerekiyor.
- Bazı yamalarda çatlak yamanın yalnızca küçük bir kısmında, maske de buna uygun şekilde küçük.

### SDNET2018
- Etiket görüntü düzeyinde, çatlak piksellerin çok küçük bir oranı olabiliyor (örneğin köprü tabliyesi örneğinde çatlak yamanın üst kenarında ince bir iz).
- İncelenen çatlaklı duvar örneğinde çatlak bu çözünürlükte gözle seçilemedi, bazı örneklerde çatlak çok silik.
- Çatlaksız örneklerde çatlağa benzeyebilecek yapılar var: kaldırımda koyu çukurlar ve çakıllar, duvarda küçük koyu gözenekler (hava boşlukları).
- Yüzey türleri arasında renk ve doku farkı büyük (gri tabliye, pembe-kahverengi kaldırım, mavimsi duvar). Gri tonlamaya dönüştürme ve kontrast normalleştirme (CLAHE) bu farkı azaltabilir.

### Çıkarımlar (ön işleme ve H2 için)
- Yanlış alarm riski: koyu gözenekler, çukurlar ve iri taneli doku. Morfolojik süzme (örneğin çok küçük koyu bileşenleri eleme) gerekebilir.
- Boyut sınırlama ve kontrast iyileştirme ön işleme hattına eklendi (bkz. bölüm 5).

## 5. Ön işleme hattı

- Kod: `src/preprocess.py` (tüm parametreler `DEFAULT_CONFIG` içinde)
- Sıra: boyutlandırma, gri tonlama, (isteğe bağlı ışık düzeltme), gürültü azaltma, CLAHE
- Başlangıç ayarı: en uzun kenar en fazla 640 piksel (büyütme yok), medyan filtre 3x3, CLAHE clipLimit=1.0 ve 8x8 blok, ışık düzeltme kapalı
- Maskeler görüntüyle aynı ölçekte, en yakın komşu enterpolasyonuyla küçültülür ve `mask > 0` ile ikili (0/1) yapılır
- Gürültü azaltma CLAHE'den önce yapılır, çünkü CLAHE gürültüyü de güçlendirir
- Denemeler: `src/make_preprocess_figure.py` (çıktılar `docs/onisleme_*.png`), toplu kontrol: `src/run_preprocess_batch.py`
- Denemeler (3 örnek görüntü, seed=42, gözle karşılaştırma): Gauss filtre medyana göre belirgin fark vermedi, medyan korundu. Işık düzeltme (arka plana bölme) örneklerdeki aydınlatma homojen olduğu için gereksiz bulundu, Crack500'de gürültüyü artırdı ve SDNET kaldırımda çatlak kenarında parlak halka artefaktı üretti. CLAHE clipLimit=2.0 asfalt dokusunu ve duvardaki gözenekleri güçlendirdi, 1.0 değerinde çatlak yine net seçilirken zemin dokusu daha sakin kaldı.
- Karar: yukarıdaki başlangıç ayarı kullanılacak. Ayarlar H2'de bölütleme sonuçlarına (F1, IoU) göre yeniden değerlendirilecek.
- Toplu kontrol: Crack500 ve SDNET2018 eğitim listelerinden rastgele 100'er görüntü (seed=42) hatasız işlendi. Crack500'de görüntü ve maske boyutları uyumlu, maske değerleri yalnızca 0 ve 1. Çıktı boyutları: Crack500'de 98 görüntü 360x640, birer görüntü 478x640 (648x484'ten küçültülmüş) ve 640x360; SDNET2018'de tümü 256x256. Çıktılar `data/processed/` altında (depoya gönderilmez).

## 6. Sentetik hasar ekleme (defect injection)

- Kod: `src/inject_defects.py` (tüm parametreler `CFG` içinde), deneme: `src/run_inject_demo.py`
- Üç hasar türü: çatlak (rastgele yürüyüşle kıvrımlı çizgi, dallanma), boya kabarması (yassı kubbeler, yükseklik haritasından ışık gölgesi), korozyon (gürültü tabanlı düzensiz lekeler, kahverengi-turuncu ton)
- Her üretimde sınıf kodlu hasar maskesi otomatik üretilir: 0 arka plan, 1 çatlak, 2 boya kabarması, 3 korozyon
- Boyutlar görüntünün en uzun kenarına göre ölçeklenir, aynı kod 256x256 yamalarda ve büyük uçak fotoğraflarında çalışır
- Tekrarlanabilirlik: her görüntü için `seed` kaydedilir (`data/synthetic/demo_metadata.csv`)
- Deneme: SDNET2018 geliştirme alt kümesinden 12 çatlaksız yamaya (her yüzey türünden 4) 4 varyant uygulandı, 48 görüntü ve maske üretildi. Figürler: `docs/defect_injection_ornekler.png`, `docs/defect_injection_maskeler.png`
- Sınırlılık: Sentetik hasarlar gerçek hasarın yerine geçmez. Parametreler uçak yüzeyi görüntüleri toplandığında gözle ayarlanacaktır.
- Gözlem (SDNET2018 beton yamalarındaki denemeler): maskeler görüntüdeki hasarla aynı konumda. Korozyon üç yüzeyde de net görünüyor. Boya kabarması ve çatlak dokulu/koyu yüzeyde (taneli kaldırım) düşük görünürlükte kalıyor. Bu yüzden test setini oluştururken her sentetik hasar için görünürlük ölçüsü hesaplanacak ve düşük görünürlüklü örnekler elenecek. Taban görüntüler hasarsız ve pürüzsüz panellerden seçilecek.

## 7. Gerçek uçak görüntüleri, maskeler ve test seti (H1 sonu)

### 7.1 Gerçek uçak görüntüleri (40 adet)

| Sınıf | Adet | Kaynak |
|---|---|---|
| Çatlak | 13 | Aircraft-Surface-Damage 9, Aircraft-Skin-Defects (MauriS) 4 |
| Boya (soyulma/kabarma) | 12 | Aircraft-Surface-Damage 6, MauriS 6 |
| Korozyon (pas) | 9 | Aircraft-Surface-Damage 9 |
| Hasarsız panel | 6 | Aircraft-Surface-Damage 5, MauriS 1 |

Kaynaklar (CC BY 4.0, atıf gerekir):
- Aircraft-Surface-Damage, Lemi Debele: https://universe.roboflow.com/lemi-debele/aircraft-surface-damage
- Aircraft-Skin-Defects-New-Dataset, MauriS: https://universe.roboflow.com/mauris/aircraft-skin-defects-new-dataset-jostu

Dosya başına kaynak, yazar, lisans ve orijinal ad `docs/aircraft_sources.csv` içinde.

**Seçim süreci.** Roboflow COCO dışa aktarımlarından aday görüntüler otomatik süzüldü
(en çok 4 kutu, kutu alanı görüntünün %2-50'si, en küçük kenar 400 px, aynı çekim
serisinden tek görüntü) ve her aday elle incelendi. Elenenler: üzerine kalemle işaret
çizilmiş, uçak olmayan (direk/kule), kutusu çok küçük, aynı seriden olan görüntüler.

### 7.2 Maskeler

Roboflow dışa aktarımları yalnızca sınır kutusu içerir. Maskeler `src/draw_masks.py` ile
**elle** çizildi (sınır kutularından ya da kendi algoritmamızdan türetilmedi; aksi hâlde
sonuçlar yapay olarak yüksek çıkardı). Kodlar: 0 arka plan, 1 çatlak, 2 boya kabarması,
3 korozyon. Kurallar:
- Çatlak ince çizgi olarak, boya soyulması ve pas dolu alan olarak işaretlendi.
- Delikler çatlak sayılmadı, maskeye girmedi.
- Hasarsız görüntülerin maskesi boş.
- `src/check_masks.py` boyut, kod ve sınıf tutarlılığını doğrular; özet `docs/masks_overview.png`.

### 7.3 Sentetik küme (60 adet)

5 hasarsız uçak tabanına (`data/raw/aircraft_clean`) `src/make_synthetic_set.py` ile
tabana 12 hasar eklendi (3 çatlak, 3 kabarma, 3 korozyon, 3 karma). Her görüntü için seed,
taban ve piksel sayıları `data/synthetic/synthetic_metadata.csv` içinde. Görünürlük ölçüsü,
hasarın gri düzeyi ile çevresindeki halkanın farkıdır; 14 kabarma görüntüsü "zayıf" işaretli.

### 7.4 Test seti (100 görüntü)

`src/make_test_set.py` 40 gerçek ve 60 sentetik görüntüyü `data/test/` altında toplar;
`test_manifest.csv` içinde `kaynak` (gercek/sentetik), sınıf ve görünürlük sütunları var.
Sızıntı kontrolü (`docs/test_set_summary.md`): taban fotoğrafları gerçek test görüntülerinden
farklı dosyalar, aynı çekim dakikasından çift yok. Test görüntüleri parametre ayarında
kullanılmayacak.

### 7.5 Sınırlılıklar

- Gerçek görüntülerin çoğu tek uçaktan ve birkaç günlük çekimden; çeşitlilik dar.
- Sentetik tabanların beşi de aynı uçak, aynı panel ve aynı çekim serisinden; tabanda
  maskelenmemiş gerçek bir ince çizik var.
- Sentetik hasarlar gerçekçi değil (çatlaklar fazla kalın ve yumuşak, kabarma kabarcık şeklinde);
  bu küme kontrollü deney içindir. Başarı rakamları gerçek 40 görüntü üzerinden raporlanmalı.
- "Boya kabarması" sınıfı gerçek verilerde çoğunlukla boya soyulması (paint-off).
- `ucak_014`'ün uçak parçası olduğu belirsiz; `ucak_016`, `ucak_017`, `ucak_025` aynı bölgeyi
  farklı sınıflarla gösteriyor. Küçük lekeler ve ince boya çatlakları maskelenmedi.