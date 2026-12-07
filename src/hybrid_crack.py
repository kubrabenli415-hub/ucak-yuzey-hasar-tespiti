"""H2 aşama 4: ridge çekirdekleri + black-hat bölgesi + uzunluk filtresi, Crack500 val kümesinde.

Çalıştır:  python src/hybrid_crack.py

Fikir (histerezis, Canny'deki mantığın benzeri):
  1) ridge yanıtı yüksek yerler = çatlağın "çekirdeği" (ince, güvenilir ama parçalı)
  2) black-hat ile bulunan koyu bölgeler = çatlağın "gövdesi" (kalın ama asfalt lekeleriyle karışık)
  3) yalnızca çekirdeğe değen koyu bölgeler tutulur; asfalt lekelerinin çoğu çekirdek taşımadığı için elenir
  4) uzunluk filtresi: sınırlayıcı kutu köşegeni MIN_UZUNLUK pikselden kısa bileşenler atılır
     (çatlak uzun bir yapıdır, taş gölgesi kısa)
Çıktı: results/h2_hybrid_val.csv, docs/h2_hybrid_ornek.png. Test kümesine dokunmaz.
"""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ridge_crack
from baseline_canny import listeyi_oku
from metrics import degerlendir, toplu_ozet
from morph_crack import blackhat
from preprocess import preprocess, preprocess_mask

ROOT = Path(__file__).resolve().parents[1]
CIKTI = ROOT / "results" / "h2_hybrid_val.csv"
ORNEK = ROOT / "docs" / "h2_hybrid_ornek.png"

ridge_crack.SIGMALAR = [2.0, 3.0, 4.0, 6.0, 9.0]   # kalın çatlaklar için bir ölçek daha
BH_CEKIRDEK = 31
CEKIRDEK_YUZDELIK = [90, 93, 96]    # ridge çekirdeği eşiği (val piksel yanıtlarının yüzdeliği)
BH_ESIKLER = [40, 55, 70]           # koyu bölge eşiği
MIN_UZUNLUKLAR = [0, 50]            # piksel; 0 = uzunluk filtresi yok
MIN_ALAN = 300


def hibrit(bh, ridge, cekirdek_esik, bh_esik, min_uzunluk):
    bolge = (bh > bh_esik).astype(np.uint8)
    cekirdek = cv2.dilate((ridge > cekirdek_esik).astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, et = cv2.connectedComponents(bolge, connectivity=8)
    ids = np.unique(et[(cekirdek > 0) & (et > 0)])
    tut = np.isin(et, ids[ids > 0]).astype(np.uint8)
    n, et, ist, _ = cv2.connectedComponentsWithStats(tut, connectivity=8)
    cikti = np.zeros_like(tut)
    for i in range(1, n):
        w, h = ist[i, cv2.CC_STAT_WIDTH], ist[i, cv2.CC_STAT_HEIGHT]
        if ist[i, cv2.CC_STAT_AREA] >= MIN_ALAN and (w * w + h * h) ** 0.5 >= min_uzunluk:
            cikti[et == i] = 1
    return cikti


def main():
    veri = []
    for yg, ym in listeyi_oku():
        gri = preprocess(cv2.imread(str(yg), cv2.IMREAD_COLOR))
        gt = preprocess_mask(cv2.imread(str(ym), cv2.IMREAD_GRAYSCALE))
        veri.append((yg.name, gri, gt))
    ridgeler = [ridge_crack.ridge_yaniti(g) for _, g, _ in veri]
    bhler = [blackhat(g, BH_CEKIRDEK) for _, g, _ in veri]
    tum = np.concatenate([r.ravel() for r in ridgeler])
    esikler = {p: float(np.percentile(tum, p)) for p in CEKIRDEK_YUZDELIK}
    print(f"Val görüntü: {len(veri)}  |  çekirdek eşikleri:", {p: round(v, 1) for p, v in esikler.items()})

    satirlar = []
    for p, ce in esikler.items():
        for be in BH_ESIKLER:
            for ml in MIN_UZUNLUKLAR:
                ozet = toplu_ozet([degerlendir(hibrit(b, r, ce, be, ml), m)
                                   for b, r, (_, _, m) in zip(bhler, ridgeler, veri)])
                satirlar.append({"cekirdek_yuzdelik": p, "bh_esik": be, "min_uzunluk": ml,
                                 "birlesik_f1": round(ozet["birlesik_f1"], 4),
                                 "birlesik_iou": round(ozet["birlesik_iou"], 4),
                                 "birlesik_f1_tol": round(ozet["birlesik_f1_tol"], 4)})
                print(f"  cekirdek %{p} bh {be} uzunluk {ml:>2} -> F1 tol {ozet['birlesik_f1_tol']:.3f}")

    CIKTI.parent.mkdir(exist_ok=True)
    with open(CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    sirali = sorted(satirlar, key=lambda s: s["birlesik_f1_tol"], reverse=True)
    print("\nEn iyi 8 (birleşik, 2 px toleranslı F1'e göre):")
    print(f"{'cekirdek%':>10}{'bh_esik':>9}{'uzunluk':>9}{'F1':>8}{'IoU':>8}{'F1 tol':>9}")
    for s in sirali[:8]:
        print(f"{s['cekirdek_yuzdelik']:>10}{s['bh_esik']:>9}{s['min_uzunluk']:>9}{s['birlesik_f1']:>8.3f}{s['birlesik_iou']:>8.3f}{s['birlesik_f1_tol']:>9.3f}")

    en = sirali[0]
    adim = max(1, len(veri) // 6)
    idx = list(range(0, len(veri), adim))[:6]
    fig, ax = plt.subplots(len(idx), 3, figsize=(9, 2.4 * len(idx)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(idx):
        ad, gri, gt = veri[i]
        tah = hibrit(bhler[i], ridgeler[i], esikler[en["cekirdek_yuzdelik"]], en["bh_esik"], en["min_uzunluk"])
        f1t = degerlendir(tah, gt)["f1_tol"]
        for c, (im, bas) in enumerate([(gri, ad[:18]), (gt, "gerçek maske"), (tah, f"hibrit (F1 tol {f1t:.2f})")]):
            ax[r, c].imshow(im, cmap="gray")
            ax[r, c].set_title(bas, fontsize=7)
            ax[r, c].axis("off")
    fig.tight_layout()
    ORNEK.parent.mkdir(exist_ok=True)
    fig.savefig(ORNEK, dpi=80)
    print("Yazıldı:", CIKTI)
    print("Yazıldı:", ORNEK)


if __name__ == "__main__":
    main()