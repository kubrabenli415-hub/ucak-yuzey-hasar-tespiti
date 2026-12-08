"""H2: dondurulmuş ridge hattını (Crack500'de ayarlanmış) uçak test setinde AYARSIZ ölçer.

Çalıştır:  python src/ucak_olcum.py            (40 gerçek test görüntüsü, dondurulmuş hat)
           python src/ucak_olcum.py --dev [--n 100]   (maket ayar kümesi, çizgi kutbu karşılaştırması)

Girdi : data/test/test_manifest.csv (+ data/test/images, data/test/masks)
Ölçülenler:
  1) çatlaklı gerçek uçak görüntüleri: F1, IoU, F1 (2 px tol.)  -- çatlak maskesi = kod 1
  2) çatlak olmayan gerçek görüntüler (hasarsız, boya, korozyon): yanlış alarm
     (görüntüde tahmin edilen alan oranı > %0,1 ise "yanlış alarm" sayılır)
  3) sentetik görüntülerden çatlak içerenler: F1, IoU (gerçekten AYRI raporlanır)
  4) görüntü başına işlem süresi (H4 hedefi: < 2 sn)
Hat ayarı değiştirilmez; sonuçlar olduğu gibi raporlanır.
Çıktı: results/h2_ucak_olcum.csv, docs/h2_ucak_ornek.png

--dev kipi: Roboflow maket kümesinin (yalnızca Cracks, 2048x2048 orijinaller) çizgi kutbunu
("koyu" / "acik" / "ikisi") karşılaştırır. Bu küme TEST değildir; ayar için kullanılabilir.
Çıktı: results/h2_ucak_dev.csv, docs/h2_ucak_dev_ornek.png
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ridge_crack
from metrics import degerlendir, toplu_ozet
from morph_crack import maske_yap
from preprocess import preprocess, preprocess_mask
from test_crack500 import SIGMALAR, ESIK, MIN_ALAN

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "test"
CIKTI = ROOT / "results" / "h2_ucak_olcum.csv"
ORNEK = ROOT / "docs" / "h2_ucak_ornek.png"
YANLIS_ALARM_ORANI = 0.001
DEV = ROOT / "data" / "raw" / "aircraft_dev_incoming"
DEV_CIKTI = ROOT / "results" / "h2_ucak_dev.csv"
DEV_ORNEK = ROOT / "docs" / "h2_ucak_dev_ornek.png"
DEV_TOL = 4                      # poligon etiketi gerçek çizgiden kalın olduğu için daha geniş tolerans
DEV_MIN_ALANLAR = [200, 800]     # ince iplik/çatlaklar için küçük alan da denenir


def tahmin_et(img, kutup="koyu"):
    ridge_crack.SIGMALAR = SIGMALAR
    gri = preprocess(img)
    return gri, maske_yap(ridge_crack.ridge_yaniti(gri, kutup), ESIK, MIN_ALAN)


def dev_listesi():
    """Maket kümesinden yalnızca Cracks etiketli, 2048x2048 orijinaller: [(ad, yol, [poligonlar])].
    Artırılmış kopyalar (aynı orijinal adı) ve 1910x1910 mozaikler atlanır."""
    liste, gorulen = [], set()
    for sp in ("train", "valid", "test"):
        yol = DEV / sp / "_annotations.coco.json"
        if not yol.exists():
            continue
        d = json.loads(yol.read_text(encoding="utf-8"))
        kat = {c["id"] for c in d["categories"] if c["name"] == "Cracks"}
        ann = defaultdict(list)
        for a in d["annotations"]:
            if a["category_id"] in kat:
                ann[a["image_id"]].append(a)
        for im in d["images"]:
            ad = im["file_name"].split(".rf.")[0]
            if ad in gorulen or (im["width"], im["height"]) != (2048, 2048) or not ann.get(im["id"]):
                continue
            gorulen.add(ad)
            polyler = [p for a in ann[im["id"]] for p in a.get("segmentation", []) if len(p) >= 6]
            liste.append((ad, DEV / sp / im["file_name"], polyler))
    return liste


def dev_olcum(n=100):
    liste = dev_listesi()
    if not liste:
        raise SystemExit(f"Maket kümesi bulunamadı: {DEV}")
    toplam = len(liste)
    if n and toplam > n:
        adim = toplam / n
        liste = [liste[int(i * adim)] for i in range(n)]
    veri = []
    for ad, yol, polyler in liste:
        m = np.zeros((2048, 2048), np.uint8)
        for p in polyler:
            cv2.fillPoly(m, [np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
        veri.append((ad, preprocess(cv2.imread(str(yol), cv2.IMREAD_COLOR)), preprocess_mask(m)))
    print(f"Maket ayar kümesi: {toplam} uygun fotoğraf, {len(veri)} tanesi ölçülüyor (tolerans {DEV_TOL} px)\n")

    ridge_crack.SIGMALAR = SIGMALAR
    ornek_idx = [int(i) for i in np.linspace(0, len(veri) - 1, 6)]
    ornek_yan = {}
    satirlar = []
    for kutup in ("koyu", "acik", "ikisi"):
        yan = [ridge_crack.ridge_yaniti(g, kutup).astype(np.float16) for _, g, _ in veri]
        ornek_yan[kutup] = {i: yan[i] for i in ornek_idx}
        tum = np.concatenate([y[::4, ::4].ravel() for y in yan]).astype(np.float32)
        esikler = {"dondurulmus": ESIK, "dev_yuzdelik_88": float(np.percentile(tum, 88))}
        for esik_ad, e in esikler.items():
            for ma in DEV_MIN_ALANLAR:
                o = toplu_ozet([degerlendir(maske_yap(y, e, ma), g, tol=DEV_TOL)
                                for y, (_, _, g) in zip(yan, veri)])
                satirlar.append({"kutup": kutup, "esik_turu": esik_ad, "esik": round(e, 2), "min_alan": ma,
                                 "n": o["n"], "f1": round(o["birlesik_f1"], 4), "iou": round(o["birlesik_iou"], 4),
                                 "f1_tol": round(o["birlesik_f1_tol"], 4)})
        del yan

    print(f"{'kutup':>6} {'eşik türü':<17}{'eşik':>7}{'min_alan':>9}{'F1':>7}{'IoU':>7}{'F1 tol':>8}")
    for s in sorted(satirlar, key=lambda s: -s["f1_tol"]):
        print(f"{s['kutup']:>6} {s['esik_turu']:<17}{s['esik']:>7.1f}{s['min_alan']:>9}"
              f"{s['f1']:>7.3f}{s['iou']:>7.3f}{s['f1_tol']:>8.3f}")
    ref = next(s for s in satirlar if s["kutup"] == "koyu" and s["esik_turu"] == "dondurulmus" and s["min_alan"] == MIN_ALAN)
    en = max(satirlar, key=lambda s: s["f1_tol"])
    print(f"\nDondurulmuş hat (koyu, eşik {ESIK}, min_alan {MIN_ALAN}) -> F1 tol {ref['f1_tol']:.3f}")
    print(f"En iyi: {en['kutup']}, {en['esik_turu']}, min_alan {en['min_alan']} -> F1 tol {en['f1_tol']:.3f}")

    DEV_CIKTI.parent.mkdir(exist_ok=True)
    with open(DEV_CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    fig, ax = plt.subplots(len(ornek_idx), 4, figsize=(11, 2.6 * len(ornek_idx)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(ornek_idx):
        ad, gri, gt = veri[i]
        t_ref = maske_yap(ornek_yan["koyu"][i], ESIK, MIN_ALAN)
        t_en = maske_yap(ornek_yan[en["kutup"]][i], en["esik"], en["min_alan"])
        for c, (im, bas) in enumerate([(gri, ad[:18]), (gt, "gerçek çatlak"),
                                       (t_ref, "dondurulmuş hat (koyu)"),
                                       (t_en, f"en iyi: {en['kutup']}")]):
            ax[r, c].imshow(im, cmap="gray")
            ax[r, c].set_title(bas, fontsize=7)
            ax[r, c].axis("off")
    fig.tight_layout()
    DEV_ORNEK.parent.mkdir(exist_ok=True)
    fig.savefig(DEV_ORNEK, dpi=70)
    print("\nYazıldı:", DEV_CIKTI)
    print("Yazıldı:", DEV_ORNEK)


def main():
    with open(TEST / "test_manifest.csv", newline="", encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    print(f"Test seti: {len(manifest)} görüntü  |  hat: sigma {SIGMALAR}, eşik {ESIK}, min_alan {MIN_ALAN}\n")

    satirlar, kayit = [], []
    for m in manifest:
        img = cv2.imread(str(TEST / "images" / m["dosya"]), cv2.IMREAD_COLOR)
        maske = cv2.imread(str(TEST / "masks" / m["maske"]), cv2.IMREAD_GRAYSCALE)
        t0 = time.perf_counter()
        gri, tah = tahmin_et(img)
        sure = time.perf_counter() - t0
        gt = preprocess_mask((maske == 1).astype(np.uint8))
        s = degerlendir(tah, gt)
        s.update({"id": m["id"], "kaynak": m["kaynak"], "sinif": m["sinif"], "sure_sn": sure,
                  "boyut": f"{img.shape[1]}x{img.shape[0]}",
                  "tahmin_orani": float(tah.mean())})
        satirlar.append(s)
        kayit.append((m, gri, gt, tah, s))

    def sec(kaynak, sartlar):
        return [s for s in satirlar if s["kaynak"] == kaynak and sartlar(s)]

    print("1) Gerçek uçak, çatlaklı görüntüler")
    g = sec("gercek", lambda s: s["gercek_px"] > 0)
    if g:
        o = toplu_ozet(g)
        print(f"   n={o['n']}   F1 {o['birlesik_f1']:.3f}   IoU {o['birlesik_iou']:.3f}   F1 tol {o['birlesik_f1_tol']:.3f}"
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

    print("\n3) Sentetik görüntüler (çatlak içerenler; gerçekten AYRI)")
    sy = sec("sentetik", lambda s: s["gercek_px"] > 0)
    if sy:
        o = toplu_ozet(sy)
        print(f"   n={o['n']}   F1 {o['birlesik_f1']:.3f}   IoU {o['birlesik_iou']:.3f}   F1 tol {o['birlesik_f1_tol']:.3f}")

    sureler = [s["sure_sn"] for s in satirlar]
    print(f"\n4) İşlem süresi: ortalama {np.mean(sureler):.2f} sn, en uzun {np.max(sureler):.2f} sn / görüntü "
          f"(H4 hedefi < 2 sn)")

    CIKTI.parent.mkdir(exist_ok=True)
    alanlar = ["id", "kaynak", "sinif", "boyut", "gercek_px", "tahmin_px", "tahmin_orani",
               "f1", "iou", "f1_tol", "kesinlik_tol", "duyarlilik_tol", "sure_sn"]
    with open(CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        for s in satirlar:
            w.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()})

    # örnek görseller: gerçek, ilk 5 çatlaklı + hasarsız + boya + korozyon
    secim = [k for k in kayit if k[0]["kaynak"] == "gercek" and k[4]["gercek_px"] > 0][:5]
    for sinif in ("hasarsiz", "boya", "korozyon"):
        secim += [k for k in kayit if k[0]["kaynak"] == "gercek" and k[0]["sinif"] == sinif][:1]
    fig, ax = plt.subplots(len(secim), 3, figsize=(9, 2.4 * len(secim)))
    ax = np.atleast_2d(ax)
    for r, (m, gri, gt, tah, s) in enumerate(secim):
        for c, (im, bas) in enumerate([(gri, f"{m['id']} ({m['sinif']})"), (gt, "gerçek çatlak maskesi"),
                                       (tah, f"tahmin (F1 tol {s['f1_tol']:.2f})")]):
            ax[r, c].imshow(im, cmap="gray")
            ax[r, c].set_title(bas, fontsize=7)
            ax[r, c].axis("off")
    fig.tight_layout()
    ORNEK.parent.mkdir(exist_ok=True)
    fig.savefig(ORNEK, dpi=80)
    print("\nYazıldı:", CIKTI)
    print("Yazıldı:", ORNEK)


if __name__ == "__main__":
    if "--dev" in sys.argv:
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 100
        dev_olcum(n)
    else:
        main()