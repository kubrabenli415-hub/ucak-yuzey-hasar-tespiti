"""H2 aşama 2: morfolojik koyu-çizgi bulma (black-hat) ile çatlak bölütleme, Crack500 val kümesinde.

Çalıştır:  python src/morph_crack.py

Hat: ön işleme -> Gauss yumuşatma -> black-hat (koyu ince yapıları öne çıkarır) -> eşik
     -> kapama (küçük boşlukları kapat) -> küçük bileşenleri ele.
Izgara: black-hat çekirdek boyutu x eşik x en küçük bileşen alanı. En iyi birleşim val'de seçilir.
Çıktı: results/h2_morph_val.csv, docs/h2_morph_ornek.png. Test kümesine dokunmaz.
"""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baseline_canny import listeyi_oku
from metrics import degerlendir, toplu_ozet
from preprocess import preprocess, preprocess_mask

ROOT = Path(__file__).resolve().parents[1]
CIKTI = ROOT / "results" / "h2_morph_val.csv"
ORNEK = ROOT / "docs" / "h2_morph_ornek.png"

SIGMA = 2.0                 # asfalt dokusunu silen ön yumuşatma
CEKIRDEKLER = [15, 31, 51]  # black-hat çekirdek boyutu (piksel); çatlak kalınlığından büyük olmalı
ESIKLER = [15, 25, 40]      # black-hat çıktısı bu değerden büyükse "çatlak adayı"
MIN_ALANLAR = [100, 300]    # bundan küçük bağlı bileşenler atılır (piksel)
KAPAMA = 5                  # kapama çekirdeği


def blackhat(gri, k):
    yumusak = cv2.GaussianBlur(gri, (0, 0), sigmaX=SIGMA)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(yumusak, cv2.MORPH_BLACKHAT, cekirdek)


def maske_yap(bh, esik, min_alan):
    m = (bh > esik).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KAPAMA, KAPAMA)))
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    temiz = np.zeros_like(m)
    for i in range(1, n):
        if ist[i, cv2.CC_STAT_AREA] >= min_alan:
            temiz[etiket == i] = 1
    return temiz


def main():
    veri = []
    for yg, ym in listeyi_oku():
        gri = preprocess(cv2.imread(str(yg), cv2.IMREAD_COLOR))
        gt = preprocess_mask(cv2.imread(str(ym), cv2.IMREAD_GRAYSCALE))
        veri.append((yg.name, gri, gt))
    print(f"Val görüntü: {len(veri)}  |  deneme sayısı: {len(CEKIRDEKLER) * len(ESIKLER) * len(MIN_ALANLAR)}")

    satirlar = []
    for k in CEKIRDEKLER:
        bhler = [blackhat(g, k) for _, g, _ in veri]
        for esik in ESIKLER:
            for min_alan in MIN_ALANLAR:
                ozet = toplu_ozet([degerlendir(maske_yap(bh, esik, min_alan), m)
                                   for bh, (_, _, m) in zip(bhler, veri)])
                satirlar.append({"cekirdek": k, "esik": esik, "min_alan": min_alan,
                                 "birlesik_f1": round(ozet["birlesik_f1"], 4),
                                 "birlesik_iou": round(ozet["birlesik_iou"], 4),
                                 "birlesik_f1_tol": round(ozet["birlesik_f1_tol"], 4),
                                 "ortalama_f1_tol": round(ozet["ortalama_f1_tol"], 4)})
                print(f"  cekirdek {k:>2} esik {esik:>2} min_alan {min_alan:>3} -> F1 tol {ozet['birlesik_f1_tol']:.3f}")

    CIKTI.parent.mkdir(exist_ok=True)
    with open(CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    sirali = sorted(satirlar, key=lambda s: s["birlesik_f1_tol"], reverse=True)
    print("\nEn iyi 8 (birleşik F1, 2 px toleranslı sıralı):")
    print(f"{'cekirdek':>9}{'esik':>6}{'min_alan':>10}{'F1':>8}{'IoU':>8}{'F1 tol':>9}")
    for s in sirali[:8]:
        print(f"{s['cekirdek']:>9}{s['esik']:>6}{s['min_alan']:>10}{s['birlesik_f1']:>8.3f}{s['birlesik_iou']:>8.3f}{s['birlesik_f1_tol']:>9.3f}")

    en = sirali[0]
    adim = max(1, len(veri) // 6)
    secili = veri[::adim][:6]
    fig, ax = plt.subplots(len(secili), 3, figsize=(9, 2.4 * len(secili)))
    ax = np.atleast_2d(ax)
    for r, (ad, gri, gt) in enumerate(secili):
        tah = maske_yap(blackhat(gri, en["cekirdek"]), en["esik"], en["min_alan"])
        f1t = degerlendir(tah, gt)["f1_tol"]
        for c, (im, bas) in enumerate([(gri, ad[:18]), (gt, "gerçek maske"), (tah, f"black-hat (F1 tol {f1t:.2f})")]):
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