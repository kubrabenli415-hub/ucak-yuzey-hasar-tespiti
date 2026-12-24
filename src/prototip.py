"""H4 prototipi: bir uçak yüzeyi fotoğrafında çatlak şüpheli bölgeleri bulup işaretler, özet rapor verir.

Çalıştır:
  python src/prototip.py <görüntü>                   # tek görüntü
  python src/prototip.py <klasör> --en-fazla 5       # klasördeki ilk 5 görüntü
  python src/prototip.py <görüntü> --model ft        # eski, daha hızlı model (14 görüntüyle ayarlı)
  python src/prototip.py <görüntü> --hizli           # hızlı mod: ft modeli, hasar türü özeti yok
  python src/prototip.py --arayuz                    # tarayıcıda görüntü yükleme arayüzü (Gradio)
  python src/prototip.py <görüntü> --klasik          # klasik mod: derin öğrenme yok, çok hızlı, daha düşük doğruluk
Çıktı: results/prototip/<ad>_sonuc.png (sol: görüntü, sağ: işaretli) ve <ad>_rapor.txt (özet rapor)

Üç bileşen:
  1) Çatlak maskesi (piksel düzeyi): uçak ayar kümesinde ince ayarlanmış U-Net, eşik 0.5 sabit (kırmızı).
     ft34 (varsayılan, 34 görüntü, girdi 1.5x): test (13 çatlaklı gerçek görüntü) F1 (2 px tol.) 0.312,
     çatlaksız 27 görüntünün 7'sinde yanlış alarm. ft (14 görüntü): F1 (2 px tol.) 0.377, 11/27 yanlış alarm.
  2) Bölge kutuları (çatlak, korozyon, boya kaybı): YOLOv8s (models/yolo_hasar_son.pt, test fotoğraflarının grupları çıkarılarak eğitildi).
     Başarı ölçümü 5 katlı gruplu çapraz doğrulama, AP50: çatlak 0.80, boya kaybı 0.64, korozyon 0.48.
     Güven eşiği 0.25 (Ultralytics varsayılanı) önceden sabit, ayarlanmadı. Ultralytics AGPL-3.0 lisanslıdır.
  3) Hasar türü özeti (H3, ResNet50 + lojistik regresyon, karo bazlı): ölçülmemiş gösterim (H3 kırpıntılarda ölçüldü).
Uyarı: ÖN TARAMA prototipidir. Güvenilir denetim aracı değildir, şüpheli bölgeyi insan uzmana işaret eder.
Uzunluk ve genişlik değerleri piksel cinsindendir (görüntü uzun kenarı <= 640 px'e küçültülür), gerçek boyut değildir.
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import unet_crack
from ucak_olcum import tahmin_et_unet_ft, tahmin_et_unet_ft34, YANLIS_ALARM_ORANI

ROOT = Path(__file__).resolve().parents[1]
CIKTI = ROOT / "results" / "prototip"
MODELLER = {"ft34": (tahmin_et_unet_ft34, unet_crack.FT34_AGIRLIK),
            "ft": (tahmin_et_unet_ft, unet_crack.FT_AGIRLIK)}
H3_YOL = ROOT / "models" / "h3_resnet50_lojistik.joblib"
TUR_AD = {"crack": "çatlak", "corrosion": "korozyon", "paint-off": "boya kaybı/dökülmesi", "healthy": "sağlam"}

YOLO_YOL = ROOT / "models" / "yolo_hasar_son.pt"
YOLO_AD = ["crack", "corrosion", "paint-off"]
YOLO_GUVEN = 0.25          # Ultralytics varsayılanı; önceden sabit, ayarlanmadı
KUTU_RENK = {"crack": (0, 220, 255), "corrosion": (0, 140, 255), "paint-off": (255, 120, 0)}   # BGR: sarı, turuncu, mavi
KUTU_ETIKET = {"crack": "CATLAK", "corrosion": "KOROZYON", "paint-off": "BOYA"}
_yolo = {}


def bolge_tespit(bgr, guven=YOLO_GUVEN):
    """YOLOv8s kutu düzeyinde tespit. Döner: [(sınıf, güven, x0, y0, x1, y1)] ya da model yoksa None."""
    if not YOLO_YOL.exists():
        return None
    if not _yolo:
        from ultralytics import YOLO
        _yolo["m"] = YOLO(str(YOLO_YOL))
    r = _yolo["m"].predict(bgr, imgsz=640, conf=guven, verbose=False)[0]
    return [(YOLO_AD[int(c)], float(p), *(int(v) for v in b))
            for c, p, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]


def kutulari_ciz(goruntu, kutular):
    for sinif, g, x0, y0, x1, y1 in kutular:
        renk = KUTU_RENK[sinif]
        cv2.rectangle(goruntu, (x0, y0), (x1, y1), renk, 2)
        cv2.putText(goruntu, f"{KUTU_ETIKET[sinif]} {g:.2f}", (x0 + 3, max(y0 - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 1)
    return goruntu


def hasar_turu_ozeti(bgr, bolum=3):
    """H3 sınıflandırıcısıyla görüntüyü karolara bölüp her karoyu sınıflar (karo kenarı = kısa kenar/bolum).
    Döner: (sınıf sayımı, karo sayısı, [(x, y, kenar, sınıf)]).
    ÖLÇÜLMEMİŞ gösterim: H3 kırpıntılar üzerinde ölçüldü (gruplu CV), tam fotoğraf karolarında değil."""
    if not H3_YOL.exists():
        return None
    from h3_doku import kirp, kirpinti_tahmin, BOYUT
    h, w = bgr.shape[:2]
    s = min(h, w) // bolum
    karolar, konum = [], []
    for yy in range(0, h - s + 1, s):
        for xx in range(0, w - s + 1, s):
            k = kirp(bgr, xx, yy, s, s)
            if k is not None:
                karolar.append(k if k.shape[:2] == (BOYUT, BOYUT)
                               else cv2.resize(k, (BOYUT, BOYUT), interpolation=cv2.INTER_AREA))
                konum.append((xx, yy, s))
    if not karolar:
        return None
    siniflar, p = kirpinti_tahmin(karolar)
    tahmin = [str(k) for k in siniflar[p.argmax(1)]]
    return Counter(tahmin), len(karolar), [(x, y, t, c) for (x, y, t), c in zip(konum, tahmin)]


def _iskelet(maske):
    """Maskenin 1 piksel kalınlığında iskeleti (piksel sayısı ~ çatlak uzunluğu). Paket yoksa None."""
    try:
        from skimage.morphology import skeletonize
        return skeletonize(maske > 0)
    except ImportError:
        pass
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.thinning((maske > 0).astype(np.uint8) * 255) > 0
    return None


def olcu(maske):
    """Maskeden özet değerler (piksel cinsinden)."""
    alan = int((maske > 0).sum())
    n, _, ist, _ = cv2.connectedComponentsWithStats((maske > 0).astype(np.uint8))
    isk = _iskelet(maske)
    uzun = int(isk.sum()) if isk is not None else None
    return {"oran": float(maske.mean()), "alan": alan, "bolge": n - 1,
            "uzunluk": uzun, "genislik": (alan / uzun) if uzun else None,
            "en_buyuk": int(ist[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0}


def rapor_metni(ad, o, suphe, sure, model):
    uz = f"~{o['uzunluk']} piksel" if o["uzunluk"] is not None else "hesaplanamadı (skimage yok)"
    gn = f"~{o['genislik']:.1f} piksel" if o["genislik"] is not None else "-"
    return "\n".join([
        f"Görüntü: {ad}   (model: {model}, segmentasyon süresi {sure:.2f} sn)",
        f"Durum: {'ÇATLAK ŞÜPHESİ VAR' if suphe else 'U-Net maskesinde çatlak şüphesi yok'}",
        f"İşaretli alan: %{100 * o['oran']:.2f} (görüntünün)",
        f"Şüpheli bölge sayısı: {o['bolge']}",
        f"Yaklaşık toplam çatlak uzunluğu: {uz}",
        f"Ortalama genişlik: {gn}",
        f"En büyük bölge: {o['en_buyuk']} piksel",
        "Not: değerler piksel cinsindendir, gerçek boyut (mm) değildir. Ön tarama sonucudur, insan uzman doğrulamalıdır.",
    ])


def _kesikli_cizgi(img, p, q, renk, uzun=6, bosluk=4):
    p = np.array(p, float)
    q = np.array(q, float)
    d = float(np.linalg.norm(q - p))
    if d == 0:
        return
    v = (q - p) / d
    t = 0.0
    while t < d:
        a = p + v * t
        b = p + v * min(t + uzun, d)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), renk, 1)
        t += uzun + bosluk


def karolari_ciz(img, karolar):
    """H3 karo tahminlerini ince KESIKLI çerçeve olarak çizer (renk = karo sınıfı; 'sağlam' karolar çizilmez).
    YOLO kutuları kalın düz çizgidir. ÖLÇÜLMEMİŞ gösterim: H3 kırpıntılarda ölçüldü, tam fotoğraf karolarında değil."""
    ad = {"crack": "catlak", "corrosion": "koroz.", "paint-off": "boya"}
    for x, y, s, c in karolar:
        renk = KUTU_RENK.get(c)
        if renk is None:
            continue
        k = [(x + 1, y + 1), (x + s - 2, y + 1), (x + s - 2, y + s - 2), (x + 1, y + s - 2)]
        for i in range(4):
            _kesikli_cizgi(img, k[i], k[(i + 1) % 4], renk)
        cv2.putText(img, "karo:" + ad[c], (x + 4, y + s - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, renk, 1)
    return img


def analiz(img, tahmin_fn, model_ad, ad, h3=True):
    """Tek görüntü analizi: (küçültülmüş görüntü, işaretli görüntü, rapor metni, toplam süre). BGR görüntüler."""
    t0 = time.perf_counter()
    gri, maske = tahmin_fn(img)
    sure = time.perf_counter() - t0
    kucuk = cv2.resize(img, (gri.shape[1], gri.shape[0]), interpolation=cv2.INTER_AREA)
    o = olcu(maske)
    suphe = o["oran"] > YANLIS_ALARM_ORANI
    kirmizi = kucuk.copy()
    kirmizi[maske > 0] = (0, 0, 255)
    isaretli = cv2.addWeighted(kucuk, 0.4, kirmizi, 0.6, 0)
    metin = rapor_metni(ad, o, suphe, sure, model_ad)
    kutular = bolge_tespit(kucuk)
    yolo_var = kutular is not None and len(kutular) > 0
    if kutular is not None:
        isaretli = kutulari_ciz(isaretli, kutular)
        say = Counter(k[0] for k in kutular)
        metin += (f"\nTespit edilen bölgeler (kutu, YOLO, güven >= {YOLO_GUVEN:.2f}; çapraz doğrulama AP50: "
                  "çatlak 0.80, boya kaybı 0.64, korozyon 0.48): "
                  + ", ".join(f"{TUR_AD[s]} {say.get(s, 0)}" for s in ("crack", "paint-off", "corrosion")))
        metin += "\nKutu renkleri: sarı = çatlak, mavi = boya kaybı, turuncu = korozyon."
    # Etiket U-Net maskesine VE YOLO kutularına bakar; "temiz" iddiası yok
    if suphe:
        etiket, renk = "CATLAK SUPHESI", (0, 0, 255)
    elif yolo_var:
        etiket, renk = "YOLO: HASAR SUPHESI", (0, 140, 255)
        metin += "\nNot: U-Net çatlak maskesi yetersiz, ancak YOLO bölge kutusu çizdi; görüntüyü insan uzman incelemeli."
    else:
        etiket, renk = "BELIRGIN HASAR BULUNAMADI", (0, 160, 0)
        metin += "\nNot: 'belirgin hasar bulunamadı' görüntünün hasarsız olduğunu kanıtlamaz."
    cv2.putText(isaretli, etiket, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)
    ozet = hasar_turu_ozeti(kucuk) if h3 else None
    if ozet:
        sayim, n, karolar = ozet
        karolari_ciz(isaretli, karolar)
        metin += "\nKaro çerçeveleri: ince kesikli çizgi, renk = karo sınıfı (sarı çatlak, turuncu korozyon, mavi boya kaybı); YOLO kutuları kalın düz çizgidir."
        metin += ("\nHasar türü özeti (H3, karo bazlı, ÖLÇÜLMEMİŞ gösterim): "
                  + ", ".join(f"{TUR_AD.get(k, k)} {v}/{n}" for k, v in sorted(sayim.items(), key=lambda kv: -kv[1])))
    toplam = time.perf_counter() - t0
    metin += f"\nToplam süre (tüm adımlar): {toplam:.2f} sn"
    return kucuk, isaretli, metin, toplam

def isle(yol, tahmin_fn, model_ad, h3=True):
    img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if img is None:
        print(f"{yol.name}: okunamadı")
        return None
    kucuk, isaretli, metin, toplam = analiz(img, tahmin_fn, model_ad, yol.name, h3)
    CIKTI.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(CIKTI / f"{yol.stem}_sonuc.png"), np.hstack([kucuk, isaretli]))
    (CIKTI / f"{yol.stem}_rapor.txt").write_text(metin, encoding="utf-8")
    print(metin + "\n")
    return toplam


def _isinma():
    """Modeller bir kez yüklensin (yükleme süresi görüntü başına süreye karışmasın)."""
    bos = np.zeros((384, 384, 3), np.uint8)
    bolge_tespit(bos)
    if H3_YOL.exists():
        hasar_turu_ozeti(bos)


def arayuz():
    """Tarayıcıda 'görüntü yükle -> işaretli görüntü + özet rapor' (Gradio). Çalıştır: python src/prototip.py --arayuz"""
    import gradio as gr
    for _, agirlik in MODELLER.values():
        unet_crack.yukle(agirlik)
    _isinma()

    def calistir(rgb, hizli):
        if rgb is None:
            return None, "Önce bir görüntü yükleyin."
        mod = "ft" if hizli else "ft34"
        _, isaretli, metin, _ = analiz(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), MODELLER[mod][0], mod,
                                       "yüklenen görüntü", h3=not hizli)
        return cv2.cvtColor(isaretli, cv2.COLOR_BGR2RGB), metin

    gr.Interface(
        fn=calistir,
        inputs=[gr.Image(type="numpy", label="Uçak yüzeyi fotoğrafı"),
                gr.Checkbox(label="Hızlı mod (ft modeli, hasar türü özeti yok)")],
        outputs=[gr.Image(label="Çatlak maskesi (kırmızı) ve bölge kutuları"),
                 gr.Textbox(label="Özet rapor", lines=14)],
        title="Uçak yüzeyi hasar ön tarama prototipi",
        description=("ÖN TARAMA: güvenilir denetim aracı değildir, şüpheli bölgeleri insan uzmana işaret eder. "
                     "Yüzeye yakın çekilmiş fotoğraflar için tasarlandı (çatlak, boya kaybı, korozyon); "
                     "uçağın tamamını gösteren uzak çekimlerde ve darbe/çukur gibi diğer hasarlarda güvenilir değildir."),
        flagging_mode="never").launch()


def analiz_klasik(img, ad):
    """KLASIK MOD (beyaz kutu, derin öğrenme yok): ince sigmalı Hessian çizgi süzgeci + görüntü başına p99 eşik
    + yapısal çizgi (panel dikişi) bastırma. U-Net, YOLO ve H3 yüklenmez. Uçak testi: F1 0.175 (2 px toleranslı 0.284).
    Görüntü düzeyinde 'çatlak var/yok' kararı bu modda ÖLÇÜLMEDİ."""
    from ucak_olcum import tahmin_et_ucak
    t0 = time.perf_counter()
    gri, maske = tahmin_et_ucak(img)
    kucuk = cv2.resize(img, (gri.shape[1], gri.shape[0]), interpolation=cv2.INTER_AREA)
    o = olcu(maske)
    kirmizi = kucuk.copy()
    kirmizi[maske > 0] = (0, 0, 255)
    isaretli = cv2.addWeighted(kucuk, 0.4, kirmizi, 0.6, 0)
    cv2.putText(isaretli, "KLASIK MOD: ADAY CIZGILER", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
    toplam = time.perf_counter() - t0
    uz = f"~{o['uzunluk']} piksel" if o["uzunluk"] is not None else "hesaplanamadı (skimage yok)"
    metin = "\n".join([
        f"Görüntü: {ad}   (KLASIK MOD, derin öğrenme yok, toplam süre {toplam:.2f} sn)",
        f"Aday çizgi alanı: %{100 * o['oran']:.2f} (görüntünün), bölge sayısı: {o['bolge']}, yaklaşık uzunluk: {uz}",
        "Not: bu mod 'çatlak var/yok' kararı vermez; çatlaksız görüntülerde de aday çizgi çıkarabilir (ölçülmedi).",
        "Not: uçak testinde piksel düzeyi F1 0.175 (2 px toleranslı 0.284); U-Net modundan düşüktür, hızlı ve açıklanabilirdir.",
        "Not: değerler piksel cinsindendir. Ön tarama sonucudur, insan uzman doğrulamalıdır.",
    ])
    return kucuk, isaretli, metin, toplam


def klasik_calistir(g, en_fazla=0):
    """--klasik: görüntü/klasör için klasik modu çalıştırır, çıktıyı results/prototip/<ad>_klasik_* olarak yazar."""
    dosyalar = [g] if g.is_file() else sorted(p for p in g.iterdir()
                                             if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if en_fazla:
        dosyalar = dosyalar[:en_fazla]
    analiz_klasik(np.zeros((384, 384, 3), np.uint8), "isinma")
    CIKTI.mkdir(parents=True, exist_ok=True)
    sureler = []
    for p in dosyalar:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"{p.name}: okunamadı")
            continue
        kucuk, isaretli, metin, toplam = analiz_klasik(img, p.name)
        cv2.imwrite(str(CIKTI / f"{p.stem}_klasik_sonuc.png"), np.hstack([kucuk, isaretli]))
        (CIKTI / f"{p.stem}_klasik_rapor.txt").write_text(metin, encoding="utf-8")
        print(metin + "\n")
        sureler.append(toplam)
    if sureler:
        print(f"KLASIK MOD: ortalama {np.mean(sureler):.2f} sn / görüntü. Çıktılar: {CIKTI}")
        print(f"n={len(sureler)}  medyan {np.median(sureler):.2f} sn  en kısa {np.min(sureler):.2f}  "
              f"en uzun {np.max(sureler):.2f}  2 sn üstü: {sum(1 for s in sureler if s > 2)} / {len(sureler)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi", nargs="?", help="görüntü dosyası veya klasör")
    ap.add_argument("--en-fazla", type=int, default=0, help="klasörde işlenecek en fazla görüntü")
    ap.add_argument("--model", choices=list(MODELLER), default="ft34", help="ft34: son model (varsayılan), ft: eski/hızlı")
    ap.add_argument("--hizli", action="store_true", help="hızlı mod: eski model (ft), hasar türü özeti yok (H4 süre hedefi)")
    ap.add_argument("--arayuz", action="store_true", help="tarayıcıda görüntü yükleme arayüzü (Gradio)")
    ap.add_argument("--klasik", action="store_true", help="klasik mod: derin öğrenme yok, U-Net/YOLO/H3 yüklenmez")
    a = ap.parse_args()
    if a.arayuz:
        arayuz()
        return
    if not a.girdi:
        ap.error("bir görüntü/klasör yolu ya da --arayuz verin")
    if a.klasik:
        klasik_calistir(Path(a.girdi), a.en_fazla)
        return
    if a.hizli:
        a.model = "ft"
    g = Path(a.girdi)
    dosyalar = [g] if g.is_file() else sorted(p for p in g.iterdir()
                                             if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if a.en_fazla:
        dosyalar = dosyalar[:a.en_fazla]
    tahmin_fn, agirlik = MODELLER[a.model]
    t0 = time.perf_counter()
    unet_crack.yukle(agirlik)
    _isinma()
    print(f"Modeller ({a.model}) yüklendi ({time.perf_counter() - t0:.1f} sn, bir kez)\n")
    sureler = [s for s in (isle(p, tahmin_fn, a.model, not a.hizli) for p in dosyalar) if s is not None]
    if sureler:
        print(f"Ortalama {np.mean(sureler):.2f} sn / görüntü (H4 hedefi < 2 sn). Çıktılar: {CIKTI}")
        print(f"n={len(sureler)}  medyan {np.median(sureler):.2f} sn  en kısa {np.min(sureler):.2f}  "
              f"en uzun {np.max(sureler):.2f}  2 sn üstü: {sum(1 for s in sureler if s > 2)} / {len(sureler)}")


if __name__ == "__main__":
    main()