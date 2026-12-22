"""H2: dondurulmuş ridge hattını (Crack500'de ayarlanmış) uçak test setinde AYARSIZ ölçer.

Çalıştır:  python src/ucak_olcum.py            (40 gerçek test görüntüsü, dondurulmuş hat)
           python src/ucak_olcum.py --dev   (maket ayar kümesi, çizgi kutbu karşılaştırması)

Girdi : data/test/test_manifest.csv (+ data/test/images, data/test/masks)
Ölçülenler:
  1) çatlaklı gerçek uçak görüntüleri: F1, IoU, F1 (2 px tol.)  -- çatlak maskesi = kod 1
  2) çatlak olmayan gerçek görüntüler (hasarsız, boya, korozyon): yanlış alarm
     (görüntüde tahmin edilen alan oranı > %0,1 ise "yanlış alarm" sayılır)
  3) sentetik görüntülerden çatlak içerenler: F1, IoU (gerçekten AYRI raporlanır)
  4) görüntü başına işlem süresi (H4 hedefi: < 2 sn)
Hat ayarı değiştirilmez; sonuçlar olduğu gibi raporlanır.
Çıktı: results/h2_ucak_olcum.csv, docs/h2_ucak_ornek.png

--dev kipi: gerçek uçak ayar kümesinde (14 görüntü, data/dev_ucak_coco) klasik hattın varyantlarını
(sigma kümesi, eşik türü, yapısal çizgi bastırma) karşılaştırır. Bu küme TEST değildir.
Çıktı: results/h2_ucak_dev.csv, docs/h2_ucak_dev_ornek.png
"""
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ridge_crack
from metrics import degerlendir, toplu_ozet, bootstrap_ci
from morph_crack import maske_yap
from preprocess import preprocess, preprocess_mask
from test_crack500 import SIGMALAR, ESIK, MIN_ALAN
import unet_crack

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "test"
CIKTI = ROOT / "results" / "h2_ucak_olcum.csv"
ORNEK = ROOT / "docs" / "h2_ucak_ornek.png"
YANLIS_ALARM_ORANI = 0.001
DEV = ROOT / "data" / "dev_ucak_coco"      # Roboflow COCO + masks/ (dev_incele.py --maske)
DEV_DISI = {"dev_033", "dev_036"} 
YENI = ROOT / "data" / "yeni_ucak_coco"     # Roboflow COCO + masks/ (dev_incele.py --maske-yeni)
SAHNE_GRUPLARI = {                          # aynı sahnenin görüntüleri aynı gruba (dHash açı farkını yakalamıyor, elle)
    "yeni_025": "siyah_kaplama", "yeni_048": "siyah_kaplama", "yeni_050": "siyah_kaplama",
    "yeni_036": "yirtik_kenar", "yeni_059": "yirtik_kenar",
    "yeni_014": "pembe_boya", "yeni_026": "pembe_boya",
    "yeni_006": "gumus_panel", "yeni_049": "gumus_panel",
}         # 033: panel derzi (çatlak değil), 036: 225x300 çok düşük çözünürlük
DEV_CIKTI = ROOT / "results" / "h2_ucak_dev.csv"
DEV_ORNEK = ROOT / "docs" / "h2_ucak_dev_ornek.png"
DEV_TOL = 2                      # Crack500 ile aynı tolerans (poligonlar çatlağı ince izliyor)
DEV_MIN_ALANLAR = [100, 200, 800]            # ince çatlaklar için küçük alanlar da denenir
DEV_SIGMALAR = {"donmus": SIGMALAR, "ince": [1.0, 1.5, 2.0, 3.0]}
DEV_ESIKLER = ["dondurulmus", "p97", "p99"]   # p97: görüntünün kendi yanıtının 97. yüzdeliği
DEV_YAPISAL = [None, 0.3, 0.5]  
# --- Uçak için DONDURULMUŞ hat: 14 görüntülük ayar kümesinde seçildi (F1 tol 0.173).
# Not: test örnekleri daha önce görsel olarak incelendi; rapora sınırlılık olarak yazılacak.
UCAK_SIGMALAR = [1.0, 1.5, 2.0, 3.0]
UCAK_YUZDELIK = 99
UCAK_MIN_ALAN = 100
UCAK_YAPISAL = 0.3              # None: kapalı; sayı: Hough uzunluğu / görüntü kenarı

def tahmin_et(img, kutup="koyu"):
    ridge_crack.SIGMALAR = SIGMALAR
    gri = preprocess(img)
    return gri, maske_yap(ridge_crack.ridge_yaniti(gri, kutup), ESIK, MIN_ALAN)

def yapisal_cizgi_temizle(maske, uzunluk_orani):
    """Uzun, düz çizgileri (panel derzi, panel kenarı, perçin sırası) tahminden siler.
    Çatlaklar kıvrımlıdır; görüntü kenarının büyük bölümünü kateden düz doğrular yapısal çizgidir."""
    m = (maske > 0).astype(np.uint8)
    h, w = m.shape
    uz = int(uzunluk_orani * max(h, w))
    dogrular = cv2.HoughLinesP(m * 255, 1, np.pi / 180, threshold=uz // 2,
                               minLineLength=uz, maxLineGap=8)
    if dogrular is None:
        return m
    sil = np.zeros_like(m)
    kalinlik = max(9, int(0.02 * max(h, w)))
    for x1, y1, x2, y2 in dogrular.reshape(-1, 4):
        cv2.line(sil, (int(x1), int(y1)), (int(x2), int(y2)), 1, kalinlik)
    return m * (1 - sil)


def varyant_tahmin(y, esik_turu, min_alan, yapisal):
    e = ESIK if esik_turu == "dondurulmus" else float(np.percentile(y.astype(np.float32), float(esik_turu[1:])))
    t = maske_yap(y, e, min_alan)
    return yapisal_cizgi_temizle(t, yapisal) if yapisal else t

def tahmin_et_ucak(img):
    """Uçak için dondurulmuş hat: ince sigmalar + görüntü başına p99 eşik + yapısal çizgi bastırma."""
    ridge_crack.SIGMALAR = UCAK_SIGMALAR
    gri = preprocess(img)
    y = ridge_crack.ridge_yaniti(gri, "koyu").astype(np.float16)
    ridge_crack.SIGMALAR = SIGMALAR
    return gri, varyant_tahmin(y, "p%d" % UCAK_YUZDELIK, UCAK_MIN_ALAN, UCAK_YAPISAL)

def tahmin_et_unet(img):
    """Crack500'de eğitilmiş U-Net, uçak için AYARSIZ (zero-shot). Girdi: klasik hatla aynı boyuta
    (uzun kenar <= 640) küçültülmüş renkli görüntü; eşik 0.5 sabit."""
    gri = preprocess(img)
    kucuk = cv2.resize(img, (gri.shape[1], gri.shape[0]), interpolation=cv2.INTER_AREA)
    return gri, (unet_crack.tahmin(kucuk) > 0).astype(np.uint8)


def tahmin_et_unet_ft(img):
    """Uçak ayar kümesinde ince ayarlanmış U-Net (models/unet_ucak_ft.pt); eşik 0.5 sabit."""
    gri = preprocess(img)
    kucuk = cv2.resize(img, (gri.shape[1], gri.shape[0]), interpolation=cv2.INTER_AREA)
    return gri, (unet_crack.tahmin(kucuk, agirlik=unet_crack.FT_AGIRLIK) > 0).astype(np.uint8)

def tahmin_et_unet_ft34(img):
    """34 görüntüyle ince ayarlı son U-Net (models/unet_ucak_ft34.pt), girdi 1.5x büyütülerek; eşik 0.5 sabit."""
    gri = preprocess(img)
    kucuk = cv2.resize(img, (gri.shape[1], gri.shape[0]), interpolation=cv2.INTER_AREA)
    return gri, (unet_crack.tahmin(kucuk, agirlik=unet_crack.FT34_AGIRLIK, buyut=unet_crack.FT34_BUYUT) > 0).astype(np.uint8)

def dev_listesi(yeni=False):
    """Gerçek uçak ayar kümesi (Roboflow COCO'dan üretilmiş maskeler): [(ad, görüntü yolu, maske yolu)].
    yeni=True: ek olarak data/yeni_ucak_coco içindeki `yeni_` görüntüleri (20)."""
    d = json.loads((DEV / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    liste = []
    for im in d["images"]:
        ad = im["file_name"].split("_jpg")[0]
        if ad not in DEV_DISI:
            liste.append((ad, DEV / "train" / im["file_name"], DEV / "masks" / (ad + ".png")))
    if yeni:
        d2 = json.loads((YENI / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
        for im in d2["images"]:
            ad = im["file_name"].split("_jpg")[0]
            if ad.startswith("yeni_"):
                liste.append((ad, YENI / "train" / im["file_name"], YENI / "masks" / (ad + ".png")))
    return sorted(liste, key=lambda t: t[0])


def ft_hazirla(yeni=False):
    """U-Net ince ayarı için ayar kümesini test hattıyla AYNI boyutta (uzun kenar <= 640)
    PNG olarak yazar. yeni=False: data/ucak_ft (14 görüntü, mevcut model bununla eğitildi, değişmez).
    yeni=True: data/ucak_ft34 (14 + 20 yeni) + sahne gruplari (gruplar.csv). Test görüntüsüne dokunmaz."""
    import csv
    hedef = ROOT / "data" / ("ucak_ft34" if yeni else "ucak_ft")
    (hedef / "images").mkdir(parents=True, exist_ok=True)
    (hedef / "masks").mkdir(parents=True, exist_ok=True)
    gruplar = []
    for ad, yol, maske_yolu in dev_listesi(yeni):
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        m = (cv2.imread(str(maske_yolu), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        gri = preprocess(img)
        kucuk = cv2.resize(img, (gri.shape[1], gri.shape[0]), interpolation=cv2.INTER_AREA)
        gt = (preprocess_mask(m) > 0).astype(np.uint8)
        assert gt.shape == kucuk.shape[:2], (ad, gt.shape, kucuk.shape)
        cv2.imwrite(str(hedef / "images" / f"{ad}.png"), kucuk)
        cv2.imwrite(str(hedef / "masks" / f"{ad}.png"), gt * 255)
        beklenen = max(m.sum() * (kucuk.shape[1] / img.shape[1]) * (kucuk.shape[0] / img.shape[0]), 1)
        print(f"{ad}: {kucuk.shape[1]}x{kucuk.shape[0]}, çatlak pikseli {int(gt.sum())}, "
              f"alan korunumu {gt.sum() / beklenen:.2f}")
        gruplar.append((ad, SAHNE_GRUPLARI.get(ad, ad)))
    if yeni:
        with open(hedef / "gruplar.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ad", "grup"])
            w.writerows(gruplar)
    print("Yazıldı:", hedef)

def dev_olcum():
    liste = dev_listesi()
    if not liste:
        raise SystemExit(f"Ayar kümesi bulunamadı: {DEV}")
    veri = []
    for ad, yol, maske_yolu in liste:
        m = (cv2.imread(str(maske_yolu), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        veri.append((ad, preprocess(cv2.imread(str(yol), cv2.IMREAD_COLOR)), preprocess_mask(m)))
    print(f"Gerçek uçak ayar kümesi: {len(veri)} görüntü (tolerans {DEV_TOL} px)\n")

    ornek_idx = [int(i) for i in np.linspace(0, len(veri) - 1, 6)]
    yanit = {}
    for sig_ad, sig in DEV_SIGMALAR.items():
        ridge_crack.SIGMALAR = sig
        yanit[sig_ad] = [ridge_crack.ridge_yaniti(g, "koyu").astype(np.float16) for _, g, _ in veri]
    ridge_crack.SIGMALAR = SIGMALAR
    if np.array_equal(yanit["donmus"][0], yanit["ince"][0]):
        print("UYARI: sigma değişimi yanıta yansımadı, ridge_crack.py kontrol edilmeli\n")

    satirlar, anahtarlar, sonuclar = [], [], []
    for sig_ad in DEV_SIGMALAR:
        for esik_turu in DEV_ESIKLER:
            for ma in DEV_MIN_ALANLAR:
                for yap in DEV_YAPISAL:
                    sonuc = [degerlendir(varyant_tahmin(y, esik_turu, ma, yap), g, tol=DEV_TOL)
                             for y, (_, _, g) in zip(yanit[sig_ad], veri)]
                    o = toplu_ozet(sonuc)
                    anahtarlar.append((sig_ad, esik_turu, ma, yap))
                    sonuclar.append(sonuc)
                    satirlar.append({"sigma": sig_ad, "esik_turu": esik_turu, "min_alan": ma,
                                     "yapisal": yap or 0, "n": o["n"], "f1": round(o["birlesik_f1"], 4),
                                     "iou": round(o["birlesik_iou"], 4), "f1_tol": round(o["birlesik_f1_tol"], 4)})

    ref_i = anahtarlar.index(("donmus", "dondurulmus", MIN_ALAN, None))
    sirali = sorted(range(len(satirlar)), key=lambda i: -satirlar[i]["f1_tol"])
    en_i = sirali[0]
    print(f"{'sigma':>7} {'eşik':<13}{'min_alan':>9}{'yapısal':>8}{'F1':>7}{'IoU':>7}{'F1 tol':>8}")
    for i in sirali[:10]:
        s = satirlar[i]
        print(f"{s['sigma']:>7} {s['esik_turu']:<13}{s['min_alan']:>9}{(s['yapisal'] or 'yok'):>8}"
              f"{s['f1']:>7.3f}{s['iou']:>7.3f}{s['f1_tol']:>8.3f}")
    print(f"\nDondurulmuş hat (referans) -> F1 tol {satirlar[ref_i]['f1_tol']:.3f}")
    print(f"En iyi: {anahtarlar[en_i]} -> F1 tol {satirlar[en_i]['f1_tol']:.3f}")
    print("(Not: seçim 14 görüntü üzerinde yapıldı, iyimser olabilir; asıl ölçüm testte.)")

    print("\nGörüntü bazında: referans vs en iyi")
    print(f"{'görüntü':<9}{'F1 ref':>8}{'F1 en iyi':>10}{'kesinlik':>9}{'duyarlılık':>11}")
    for (ad, _, _), s0, s1 in zip(veri, sonuclar[ref_i], sonuclar[en_i]):
        print(f"{ad:<9}{s0['f1_tol']:>8.3f}{s1['f1_tol']:>10.3f}{s1['kesinlik_tol']:>9.3f}{s1['duyarlilik_tol']:>11.3f}")

    DEV_CIKTI.parent.mkdir(exist_ok=True)
    with open(DEV_CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    sig_e, esik_e, ma_e, yap_e = anahtarlar[en_i]
    fig, ax = plt.subplots(len(ornek_idx), 4, figsize=(11, 2.6 * len(ornek_idx)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(ornek_idx):
        ad, gri, gt = veri[i]
        t_ref = varyant_tahmin(yanit["donmus"][i], "dondurulmus", MIN_ALAN, None)
        t_en = varyant_tahmin(yanit[sig_e][i], esik_e, ma_e, yap_e)
        for c, (im, bas) in enumerate([(gri, ad), (gt, "gerçek çatlak"),
                                       (t_ref, "dondurulmuş hat"), (t_en, "en iyi varyant")]):
            ax[r, c].imshow(im, cmap="gray")
            ax[r, c].set_title(bas, fontsize=7)
            ax[r, c].axis("off")
    fig.tight_layout()
    DEV_ORNEK.parent.mkdir(exist_ok=True)
    fig.savefig(DEV_ORNEK, dpi=70)
    print("\nYazıldı:", DEV_CIKTI)
    print("Yazıldı:", DEV_ORNEK)


YONTEMLER = {"eski": tahmin_et, "yeni": tahmin_et_ucak, "unet": tahmin_et_unet, "unet_ft": tahmin_et_unet_ft,
             "unet_ft34": tahmin_et_unet_ft34}


def test_olc(tahmin_fn, manifest):
    """Bir hattı test görüntülerinde ölçer: [(manifest satırı, gri, gt, tahmin, sonuç sözlüğü)]."""
    kayit = []
    for m in manifest:
        img = cv2.imread(str(TEST / "images" / m["dosya"]), cv2.IMREAD_COLOR)
        maske = cv2.imread(str(TEST / "masks" / m["maske"]), cv2.IMREAD_GRAYSCALE)
        t0 = time.perf_counter()
        gri, tah = tahmin_fn(img)
        sure = time.perf_counter() - t0
        gt = preprocess_mask((maske == 1).astype(np.uint8))
        s = degerlendir(tah, gt)
        s.update({"id": m["id"], "kaynak": m["kaynak"], "sinif": m["sinif"], "sure_sn": sure,
                  "boyut": f"{img.shape[1]}x{img.shape[0]}", "tahmin_orani": float(tah.mean())})
        kayit.append((m, gri, gt, tah, s))
    return kayit


def test_rapor(ad, satirlar):
    def sec(kaynak, sartlar):
        return [s for s in satirlar if s["kaynak"] == kaynak and sartlar(s)]

    print(f"\n===== {ad} hat =====")
    print("1) Gerçek uçak, çatlaklı görüntüler")
    g = sec("gercek", lambda s: s["gercek_px"] > 0)
    if g:
        o = toplu_ozet(g)
        lo, hi = bootstrap_ci(g, "birlesik_f1_tol")
        print(f"   n={o['n']}   F1 {o['birlesik_f1']:.3f}   IoU {o['birlesik_iou']:.3f}   "
              f"F1 tol {o['birlesik_f1_tol']:.3f} (%95 GA {lo:.3f}-{hi:.3f})"
              f"   | görüntü ortalaması: F1 tol {o['ortalama_f1_tol']:.3f}")
        bulunamayan = sum(1 for s in g if s["tp"] == 0)
        print(f"   hiç çatlak pikseli bulunamayan görüntü: {bulunamayan} / {len(g)}")

    print("\n2) Gerçek uçak, çatlak OLMAYAN görüntülerde yanlış alarm")
    for sinif in ("hasarsiz", "boya", "korozyon"):
        ss = sec("gercek", lambda s, c=sinif: s["sinif"] == c and s["gercek_px"] == 0)
        if ss:
            alarm = sum(1 for s in ss if s["tahmin_orani"] > YANLIS_ALARM_ORANI)
            ort = 100 * float(np.mean([s["tahmin_orani"] for s in ss]))
            print(f"   {sinif:9s}: {alarm} / {len(ss)} görüntüde yanlış alarm, ortalama tahmin alanı %{ort:.2f}")
    gercek = [s for s in satirlar if s["kaynak"] == "gercek"]
    var = [s for s in gercek if s["gercek_px"] > 0]
    yok = [s for s in gercek if s["gercek_px"] == 0]
    tp = sum(1 for s in var if s["tahmin_orani"] > YANLIS_ALARM_ORANI)
    fp = sum(1 for s in yok if s["tahmin_orani"] > YANLIS_ALARM_ORANI)
    print(f"   Görüntü düzeyi (çatlak var/yok): çatlaklı {tp}/{len(var)} yakalandı, "
          f"çatlaksız {fp}/{len(yok)} yanlış alarm")

    print("\n3) Sentetik görüntüler (çatlak içerenler; gerçekten AYRI)")
    sy = sec("sentetik", lambda s: s["gercek_px"] > 0)
    if sy:
        o = toplu_ozet(sy)
        print(f"   n={o['n']}   F1 {o['birlesik_f1']:.3f}   IoU {o['birlesik_iou']:.3f}   F1 tol {o['birlesik_f1_tol']:.3f}")

    sureler = [s["sure_sn"] for s in satirlar]
    print(f"\n4) İşlem süresi: ortalama {np.mean(sureler):.2f} sn, en uzun {np.max(sureler):.2f} sn / görüntü "
          f"(H4 hedefi < 2 sn)")


def main():
    with open(TEST / "test_manifest.csv", newline="", encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    print(f"Test seti: {len(manifest)} görüntü")
    print(f"eski hat (Crack500'de ayarlı): sigma {SIGMALAR}, eşik {ESIK}, min_alan {MIN_ALAN}")
    print(f"yeni hat (h2-ucak-donduruldu): sigma {UCAK_SIGMALAR}, p{UCAK_YUZDELIK}, "
          f"min_alan {UCAK_MIN_ALAN}, yapısal {UCAK_YAPISAL}")

    print("U-Net (Crack500'de eğitilmiş, uçak için AYARSIZ): eşik 0.5, girdi uzun kenar <= 640")
    unet_crack.yukle()   # model yükleme süresi görüntü başına süreye karışmasın
    unet_crack.yukle(unet_crack.FT_AGIRLIK)
    unet_crack.yukle(unet_crack.FT34_AGIRLIK)

    kayitlar = {ad: test_olc(fn, manifest) for ad, fn in YONTEMLER.items()}
    for ad, kayit in kayitlar.items():
        test_rapor(ad, [k[4] for k in kayit])

    CIKTI.parent.mkdir(exist_ok=True)
    alanlar = ["hat", "id", "kaynak", "sinif", "boyut", "gercek_px", "tahmin_px", "tahmin_orani",
               "f1", "iou", "f1_tol", "kesinlik_tol", "duyarlilik_tol", "sure_sn"]
    with open(CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        for ad, kayit in kayitlar.items():
            for k in kayit:
                satir = {"hat": ad, **k[4]}
                w.writerow({kk: round(v, 5) if isinstance(v, float) else v for kk, v in satir.items()})

    # örnek görseller: ilk 5 çatlaklı + hasarsız + boya + korozyon
        uclu = list(zip(kayitlar["eski"], kayitlar["yeni"], kayitlar["unet"], kayitlar["unet_ft"]))
    secim = [c for c in uclu if c[0][0]["kaynak"] == "gercek" and c[0][4]["gercek_px"] > 0][:5]
    for sinif in ("hasarsiz", "boya", "korozyon"):
        secim += [c for c in uclu if c[0][0]["kaynak"] == "gercek" and c[0][0]["sinif"] == sinif][:1]
        fig, ax = plt.subplots(len(secim), 6, figsize=(16, 2.4 * len(secim)))
    ax = np.atleast_2d(ax)
    for r, (e, y, u, f) in enumerate(secim):
        m, gri, gt = e[0], e[1], e[2]
        for c, (im, bas) in enumerate([(gri, f"{m['id']} ({m['sinif']})"), (gt, "gerçek çatlak maskesi"),
                                       (e[3], f"eski hat (F1 tol {e[4]['f1_tol']:.2f})"),
                                       (y[3], f"yeni hat (F1 tol {y[4]['f1_tol']:.2f})"),
                                       (u[3], f"U-Net (F1 tol {u[4]['f1_tol']:.2f})"),
                                       (f[3], f"U-Net ince ayar (F1 tol {f[4]['f1_tol']:.2f})")]):
            ax[r, c].imshow(im, cmap="gray")
            ax[r, c].set_title(bas, fontsize=7)
            ax[r, c].axis("off")
    fig.tight_layout()
    ORNEK.parent.mkdir(exist_ok=True)
    fig.savefig(ORNEK, dpi=80)
    print("\nYazıldı:", CIKTI)
    print("Yazıldı:", ORNEK)

def cv_olc(ad="buyut1_ep0", birlestir="unet"):
    """Sahne-grubu çapraz doğrulama tahminlerini (results/cv/<ad>) 34 görüntülük ayar havuzunda puanlar.
    Her görüntü, kendi sahnesini görmemiş bir modelle tahmin edilmiştir (unet_crack.py --cv). Test kümesine dokunmaz."""
    import csv
    etiket = ad if birlestir == "unet" else f"{ad}_{birlestir}"
    from metrics import degerlendir, toplu_ozet
    kl = ROOT / "results" / "cv" / ad
    ft = ROOT / "data" / "ucak_ft34"
    with open(ft / "gruplar.csv", newline="", encoding="utf-8") as f:
        grup = {s["ad"]: s["grup"] for s in csv.DictReader(f)}
    sonuc = {}
    for a in sorted(grup):
        gt = cv2.imread(str(ft / "masks" / f"{a}.png"), cv2.IMREAD_GRAYSCALE)
        tah = cv2.imread(str(kl / f"{a}_maske.png"), cv2.IMREAD_GRAYSCALE)
        if birlestir != "unet":          # hibrit: dondurulmuş klasik hat + U-Net (CV tahmini)
            img = cv2.imread(str(ft / "images" / f"{a}.png"), cv2.IMREAD_COLOR)
            kla = tahmin_et_ucak(img)[1] > 0
            if kla.shape != tah.shape:
                kla = cv2.resize(kla.astype(np.uint8), (tah.shape[1], tah.shape[0]),
                                 interpolation=cv2.INTER_NEAREST) > 0
            u = tah > 0
            tah = ((u | kla) if birlestir == "or" else (u & kla)).astype(np.uint8) * 255
        sonuc[a] = degerlendir(tah, gt)

    def yaz(adlar, baslik):
        o = toplu_ozet([sonuc[a] for a in adlar])
        print(f"{baslik:8s} n={o['n']:2d}  F1 {o['birlesik_f1']:.3f}  IoU {o['birlesik_iou']:.3f}  "
              f"F1 tol {o['birlesik_f1_tol']:.3f}  (görüntü ort. F1 tol {o['ortalama_f1_tol']:.3f})")

    print(f"Çapraz doğrulama: {etiket}")
    yaz(sorted(sonuc), "tümü")
    yaz([a for a in sorted(sonuc) if a.startswith("dev_")], "dev_")
    yaz([a for a in sorted(sonuc) if a.startswith("yeni_")], "yeni_")
    gruplar = sorted(set(grup.values()))
    uyeler = {g: [a for a in grup if grup[a] == g] for g in gruplar}
    rng = np.random.default_rng(0)
    f1s, f1ts = [], []
    for _ in range(1000):                       # sahne grubu düzeyinde bootstrap
        sec = rng.integers(0, len(gruplar), len(gruplar))
        o = toplu_ozet([sonuc[a] for i in sec for a in uyeler[gruplar[i]]])
        f1s.append(o["birlesik_f1"])
        f1ts.append(o["birlesik_f1_tol"])
    a1, a2 = np.percentile(f1s, [2.5, 97.5])
    b1, b2 = np.percentile(f1ts, [2.5, 97.5])
    print(f"%95 GA (grup bootstrap): F1 {a1:.3f}–{a2:.3f} | F1 tol {b1:.3f}–{b2:.3f}")
    yol = ROOT / "results" / f"h2_cv_{etiket}.csv"
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ad", "grup", "f1", "iou", "f1_tol", "tahmin_px", "gercek_px"])
        for a in sorted(sonuc):
            s = sonuc[a]
            w.writerow([a, grup[a], f"{s['f1']:.4f}", f"{s['iou']:.4f}", f"{s['f1_tol']:.4f}",
                        s["tahmin_px"], s["gercek_px"]])
    print("Yazıldı:", yol.name)


def _wilson(k, n, z=1.96):
    """Küçük örneklem için oran güven aralığı (Wilson)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def yolo_birlestir():
    """Görüntü düzeyi (çatlak var/yok), gerçek uçak test görüntüleri.
    Üç yöntem: U-Net ft34 | YOLO (crack kutusu, güven >= 0.25) | birleşim (U-Net VEYA YOLO).
    Kural ölçümden ÖNCE sabittir; sonuca bakılıp değiştirilmez."""
    import prototip
    with open(TEST / "test_manifest.csv", newline="", encoding="utf-8-sig") as f:
        manifest = [m for m in csv.DictReader(f) if m["kaynak"] == "gercek"]
    unet_crack.yukle(unet_crack.FT34_AGIRLIK)
    satirlar = []
    for m in manifest:
        img = cv2.imread(str(TEST / "images" / m["dosya"]), cv2.IMREAD_COLOR)
        maske = cv2.imread(str(TEST / "masks" / m["maske"]), cv2.IMREAD_GRAYSCALE)
        var = int((maske == 1).sum()) > 0
        _, tah = tahmin_et_unet_ft34(img)
        u = float(tah.mean()) > YANLIS_ALARM_ORANI
        kutular = prototip.bolge_tespit(img) or []
        y = any(k[0] == "crack" for k in kutular)
        satirlar.append({"id": m["id"], "sinif": m["sinif"], "gercek_var": int(var),
                         "unet": int(u), "yolo": int(y), "birlesim": int(u or y)})
    var = [s for s in satirlar if s["gercek_var"]]
    yok = [s for s in satirlar if not s["gercek_var"]]
    print(f"\nGerçek test görüntüsü: {len(satirlar)} (çatlaklı {len(var)}, çatlaksız {len(yok)})")
    for ad, anahtar in [("U-Net ince ayar (ft34)", "unet"), ("YOLO (crack kutusu)", "yolo"),
                        ("U-Net VEYA YOLO", "birlesim")]:
        tp = sum(s[anahtar] for s in var)
        fp = sum(s[anahtar] for s in yok)
        a1, b1 = _wilson(tp, len(var))
        a2, b2 = _wilson(fp, len(yok))
        print(f"\n{ad}")
        print(f"   çatlaklı yakalanan : {tp}/{len(var)}  (%{100*tp/max(len(var),1):.0f}, %95 GA {100*a1:.0f}-{100*b1:.0f})")
        print(f"   yanlış alarm       : {fp}/{len(yok)}  (%{100*fp/max(len(yok),1):.0f}, %95 GA {100*a2:.0f}-{100*b2:.0f})")
        for sinif in ("hasarsiz", "boya", "korozyon"):
            ss = [s for s in yok if s["sinif"] == sinif]
            if ss:
                print(f"      {sinif:9s}: {sum(s[anahtar] for s in ss)}/{len(ss)} yanlış alarm")
    yol = CIKTI.parent / "ucak_goruntu_duzeyi.csv"
    with open(yol, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)
    print("\nYazıldı:", yol)

if __name__ == "__main__":
    if "--dev" in sys.argv:
        dev_olcum()
    elif "--ft-hazirla" in sys.argv:
        ft_hazirla()
    elif "--ft-hazirla-34" in sys.argv:
        ft_hazirla(yeni=True)
    elif "--cv-olc" in sys.argv:
        cv_olc(sys.argv[sys.argv.index("--cv-olc") + 1])
    elif "--yolo-birlestir" in sys.argv:
        yolo_birlestir()
    else:
        main()