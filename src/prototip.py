"""H4 prototipi: bir uçak yüzeyi fotoğrafında çatlak şüpheli bölgeleri bulup işaretler, özet rapor verir.

Çalıştır:
  python src/prototip.py <görüntü>                   # tek görüntü
  python src/prototip.py <klasör> --en-fazla 5       # klasördeki ilk 5 görüntü
  python src/prototip.py <görüntü> --model ft        # eski, daha hızlı model (14 görüntüyle ayarlı)
  python src/prototip.py <görüntü> --hizli           # hızlı mod: ft modeli, hasar türü özeti yok (<2 sn)
  python src/prototip.py --arayuz                    # tarayıcıda görüntü yükleme arayüzü (Gradio)
Çıktı: results/prototip/<ad>_sonuc.png (sol: görüntü, sağ: çatlak şüpheli bölgeler kırmızı)
       results/prototip/<ad>_rapor.txt (özet rapor)

Motor: uçak ayar kümesinde ince ayarlanmış U-Net (eşik 0.5 sabit).
  ft34 (varsayılan, son model; 34 görüntü, girdi 1.5x büyütülür): test (13 çatlaklı gerçek görüntü)
       F1 (2 px tol.) 0.312, çatlaksız 27 görüntünün 7'sinde yanlış alarm, CPU'da ort. 2.59 sn.
  ft   (14 görüntü): test F1 (2 px tol.) 0.377, çatlaksız görüntülerin 11/27'sinde yanlış alarm, CPU'da ort. 1.10 sn.
Uyarı: ÖN TARAMA prototipidir. Güvenilir denetim aracı değildir, şüpheli bölgeyi insan uzmana işaret eder.
Uzunluk ve genişlik değerleri piksel cinsindendir (görüntü uzun kenarı <= 640 px'e küçültülür), gerçek boyut değildir.
"""
import argparse
import time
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
TUR_AD = {"crack": "çatlak", "corrosion": "korozyon", "paint-off": "boya kabarması/dökülmesi", "healthy": "sağlam"}
KARO_RENK = {"corrosion": (0, 140, 255), "paint-off": (255, 120, 0), "crack": (0, 220, 255)}   # BGR: turuncu, mavi, sarı
KARO_ETIKET = {"corrosion": "KOROZYON", "paint-off": "BOYA", "crack": "CATLAK(H3)"}


def karolari_ciz(goruntu, karolar):
    """H3'ün 'sağlam' dışı karolarını renkli çerçeve + etiketle çizer (çatlak maskesinin üstüne)."""
    for x, y, s, sinif in karolar:
        renk = KARO_RENK.get(sinif)
        if renk is None:
            continue
        cv2.rectangle(goruntu, (x + 1, y + 1), (x + s - 2, y + s - 2), renk, 2)
        cv2.putText(goruntu, KARO_ETIKET[sinif], (x + 6, y + s - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 1)
    return goruntu

def hasar_turu_ozeti(bgr, bolum=3):
    """H3 sınıflandırıcısıyla görüntüyü karolara bölüp her karoyu sınıflar (karo kenarı = kısa kenar/bolum).
    Döner: (sınıf sayımı, karo sayısı, [(x, y, kenar, sınıf)]).
    ÖLÇÜLMEMİŞ gösterim: H3 kırpıntılar üzerinde ölçüldü (gruplu CV), tam fotoğraf karolarında değil."""
    if not H3_YOL.exists():
        return None
    from collections import Counter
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
        f"Görüntü: {ad}   (model: {model}, süre {sure:.2f} sn)",
        f"Durum: {'ÇATLAK ŞÜPHESİ VAR' if suphe else 'çatlak şüphesi yok'}",
        f"İşaretli alan: %{100 * o['oran']:.2f} (görüntünün)",
        f"Şüpheli bölge sayısı: {o['bolge']}",
        f"Yaklaşık toplam çatlak uzunluğu: {uz}",
        f"Ortalama genişlik: {gn}",
        f"En büyük bölge: {o['en_buyuk']} piksel",
        "Not: değerler piksel cinsindendir, gerçek boyut (mm) değildir. Ön tarama sonucudur, insan uzman doğrulamalıdır.",
    ])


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
    cv2.putText(isaretli, "CATLAK SUPHESI" if suphe else "TEMIZ", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255) if suphe else (0, 160, 0), 2)
    metin = rapor_metni(ad, o, suphe, sure, model_ad)
    ozet = hasar_turu_ozeti(kucuk) if h3 else None
    if ozet:
        sayim, n, karolar = ozet
        isaretli = karolari_ciz(isaretli, karolar)
        metin += ("\nHasar türü özeti (H3, karo bazlı, ÖLÇÜLMEMİŞ gösterim): "
                  + ", ".join(f"{TUR_AD.get(k, k)} {v}/{n}" for k, v in sorted(sayim.items(), key=lambda kv: -kv[1])))
        metin += "\nRenkli çerçeveler (H3, ölçülmemiş): turuncu = korozyon, mavi = boya kabarması, sarı = çatlak (H3)."
    toplam = time.perf_counter() - t0
    metin += f"\nToplam süre ({'segmentasyon + hasar türü özeti' if ozet else 'yalnızca segmentasyon'}): {toplam:.2f} sn"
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


def arayuz():
    """Tarayıcıda 'görüntü yükle -> işaretli görüntü + özet rapor' (Gradio). Çalıştır: python src/prototip.py --arayuz"""
    import gradio as gr
    for _, agirlik in MODELLER.values():
        unet_crack.yukle(agirlik)
    if H3_YOL.exists():
        hasar_turu_ozeti(np.zeros((384, 384, 3), np.uint8))   # ResNet50 bir kez yüklensin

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
        outputs=[gr.Image(label="Çatlak şüpheli bölgeler (kırmızı)"),
                 gr.Textbox(label="Özet rapor", lines=12)],
        title="Uçak yüzeyi çatlak ön tarama prototipi",
        description=("ÖN TARAMA: güvenilir denetim aracı değildir, şüpheli bölgeleri insan uzmana işaret eder. "
                "Yüzeye yakın çekilmiş fotoğraflar için tasarlandı (çatlak, boya kabarması, korozyon); "
                "uçağın tamamını gösteren uzak çekimlerde ve darbe/çukur gibi diğer hasarlarda güvenilir değildir."),
        flagging_mode="never").launch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi", nargs="?", help="görüntü dosyası veya klasör")
    ap.add_argument("--en-fazla", type=int, default=0, help="klasörde işlenecek en fazla görüntü")
    ap.add_argument("--model", choices=list(MODELLER), default="ft34", help="ft34: son model (varsayılan), ft: eski/hızlı")
    ap.add_argument("--hizli", action="store_true", help="hızlı mod: eski model (ft), hasar türü özeti yok (H4 süre hedefi)")
    ap.add_argument("--arayuz", action="store_true", help="tarayıcıda görüntü yükleme arayüzü (Gradio)")
    a = ap.parse_args()
    if a.arayuz:
        arayuz()
        return
    if not a.girdi:
        ap.error("bir görüntü/klasör yolu ya da --arayuz verin")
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
    if H3_YOL.exists() and not a.hizli:
        hasar_turu_ozeti(np.zeros((384, 384, 3), np.uint8))   # ResNet50 bir kez yüklensin (süreye karışmasın)
    print(f"Model ({a.model}) yüklendi ({time.perf_counter() - t0:.1f} sn, bir kez)\n")
    sureler = [s for s in (isle(p, tahmin_fn, a.model, not a.hizli) for p in dosyalar) if s is not None]
    if sureler:
        print(f"Ortalama {np.mean(sureler):.2f} sn / görüntü (H4 hedefi < 2 sn). Çıktılar: {CIKTI}")

if __name__ == "__main__":
    main()