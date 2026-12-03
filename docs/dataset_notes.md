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