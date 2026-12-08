"""H2: dondurulmuş ridge hattını (Crack500'de ayarlanmış) uçak test setinde AYARSIZ ölçer.

Çalıştır:  python src/ucak_olcum.py

Girdi : data/test/test_manifest.csv (+ data/test/images, data/test/masks)
Ölçülenler:
  1) çatlaklı gerçek uçak görüntüleri: F1, IoU, F1 (2 px tol.)  -- çatlak maskesi = kod 1
  2) çatlak olmayan gerçek görüntüler (hasarsız, boya, korozyon): yanlış alarm
     (görüntüde tahmin edilen alan oranı > %0,1 ise "yanlış alarm" sayılır)
  3) sentetik görüntülerden çatlak içerenler: F1, IoU (gerçekten AYRI raporlanır)
  4) görüntü başına işlem süresi (H4 hedefi: < 2 sn)
Hat ayarı değiştirilmez; sonuçlar olduğu gibi raporlanır.
Çıktı: results/h2_ucak_olcum.csv, docs/h2_ucak_ornek.png
"""
import csv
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


def tahmin_et(img):
    ridge_crack.SIGMALAR = SIGMALAR
    gri = preprocess(img)
    return gri, maske_yap(ridge_crack.ridge_yaniti(gri), ESIK, MIN_ALAN)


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
    main()