"""H2 aşama 3: Hessian tabanlı çizgi (ridge) filtresi ile çatlak bölütleme, Crack500 val kümesinde.

Çalıştır:  python src/ridge_crack.py

Fikir: çatlak koyu ve UZUN bir çizgidir; asfalt taşlarının gölgeleri koyu ama YUVARLAK lekelerdir.
Hessian matrisinin iki özdeğeri bunu ayırır: çizgide biri büyük, öteki ~0; lekede ikisi de büyük.
Çizgi yanıtı:  R = max(0, l1 - |l2|)   (l1 >= l2 özdeğerler, koyu yapı için l1 pozitif)
Birden çok ölçekte (sigma) hesaplanıp en büyüğü alınır.
Eşik, val kümesindeki tüm piksel yanıtlarının yüzdeliğinden seçilir (mutlak değeri de yazılır).
Karşılaştırma için black-hat'in daha yüksek eşikli halleri de aynı tabloda ölçülür.
Çıktı: results/h2_ridge_val.csv, docs/h2_ridge_ornek.png. Test kümesine dokunmaz.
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
from morph_crack import blackhat, maske_yap
from preprocess import preprocess, preprocess_mask

ROOT = Path(__file__).resolve().parents[1]
CIKTI = ROOT / "results" / "h2_ridge_val.csv"
ORNEK = ROOT / "docs" / "h2_ridge_ornek.png"

SIGMALAR = [2.0, 3.0, 4.0, 6.0, 9.0, 12.0, 16.0]      # çizgi kalınlığı ölçekleri
YUZDELIKLER = [85, 88, 90, 92, 94]       # eşik: tüm val piksel yanıtlarının bu yüzdeliği
MIN_ALANLAR = [400, 800, 1200]
BH_CEKIRDEK = 31                     # karşılaştırma: black-hat
BH_ESIKLER = [40, 55, 70, 90]


def ridge_yaniti(gri, kutup="koyu"):
    """kutup: "koyu" (koyu çizgi, varsayılan), "acik" (açık çizgi) veya "ikisi" (ikisinin maksimumu)."""
    g0 = gri.astype(np.float32)
    en = np.zeros_like(g0)
    for s in SIGMALAR:
        g = cv2.GaussianBlur(g0, (0, 0), sigmaX=s)
        gy, gx = np.gradient(g)
        gxy, gxx = np.gradient(gx)
        gyy, _ = np.gradient(gy)
        ort = (gxx + gyy) / 2.0
        fark = np.sqrt(((gxx - gyy) / 2.0) ** 2 + gxy ** 2)
        l1, l2 = ort + fark, ort - fark          # l1 >= l2
        koyu = np.maximum(0.0, l1 - np.abs(l2))   # koyu çizgi: büyük özdeğer pozitif
        acik = np.maximum(0.0, -l2 - np.abs(l1))  # açık çizgi: küçük özdeğer negatif
        if kutup == "koyu":
            r = koyu
        elif kutup == "acik":
            r = acik
        else:
            r = np.maximum(koyu, acik)
        en = np.maximum(en, r * s * s)           # s^2: ölçekler arası eşitleme
    return en


def main():
    veri = []
    for yg, ym in listeyi_oku():
        gri = preprocess(cv2.imread(str(yg), cv2.IMREAD_COLOR))
        gt = preprocess_mask(cv2.imread(str(ym), cv2.IMREAD_GRAYSCALE))
        veri.append((yg.name, gri, gt))
    yanitlar = [ridge_yaniti(g) for _, g, _ in veri]
    tum = np.concatenate([y.ravel() for y in yanitlar])
    esikler = {p: float(np.percentile(tum, p)) for p in YUZDELIKLER}
    print(f"Val görüntü: {len(veri)}")
    print("Eşikler (yüzdelik -> yanıt):", {p: round(v, 2) for p, v in esikler.items()})

    satirlar = []
    for p, e in esikler.items():
        for min_alan in MIN_ALANLAR:
            ozet = toplu_ozet([degerlendir(maske_yap(y, e, min_alan), m)
                               for y, (_, _, m) in zip(yanitlar, veri)])
            satirlar.append({"yontem": "ridge", "ayar": f"yuzdelik {p} (esik {e:.1f}) min_alan {min_alan}",
                             "birlesik_f1": round(ozet["birlesik_f1"], 4),
                             "birlesik_iou": round(ozet["birlesik_iou"], 4),
                             "birlesik_f1_tol": round(ozet["birlesik_f1_tol"], 4)})
            print(f"  ridge yuzdelik {p} min_alan {min_alan} -> F1 tol {ozet['birlesik_f1_tol']:.3f}")
    bhler = [blackhat(g, BH_CEKIRDEK) for _, g, _ in veri]
    for e in BH_ESIKLER:
        ozet = toplu_ozet([degerlendir(maske_yap(b, e, 300), m) for b, (_, _, m) in zip(bhler, veri)])
        satirlar.append({"yontem": "black-hat", "ayar": f"cekirdek {BH_CEKIRDEK} esik {e} min_alan 300",
                         "birlesik_f1": round(ozet["birlesik_f1"], 4),
                         "birlesik_iou": round(ozet["birlesik_iou"], 4),
                         "birlesik_f1_tol": round(ozet["birlesik_f1_tol"], 4)})
        print(f"  black-hat esik {e} -> F1 tol {ozet['birlesik_f1_tol']:.3f}")

    CIKTI.parent.mkdir(exist_ok=True)
    with open(CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    sirali = sorted(satirlar, key=lambda s: s["birlesik_f1_tol"], reverse=True)
    print("\nEn iyi 8 (birleşik, 2 px toleranslı F1'e göre):")
    print(f"{'yöntem':>10}  {'ayar':<44}{'F1':>7}{'IoU':>7}{'F1 tol':>8}")
    for s in sirali[:8]:
        print(f"{s['yontem']:>10}  {s['ayar']:<44}{s['birlesik_f1']:>7.3f}{s['birlesik_iou']:>7.3f}{s['birlesik_f1_tol']:>8.3f}")

    en_ridge = max((s for s in satirlar if s["yontem"] == "ridge"), key=lambda s: s["birlesik_f1_tol"])
    p = int(en_ridge["ayar"].split()[1])
    ma = int(en_ridge["ayar"].split()[-1])
    adim = max(1, len(veri) // 6)
    idx = list(range(0, len(veri), adim))[:6]
    fig, ax = plt.subplots(len(idx), 3, figsize=(9, 2.4 * len(idx)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(idx):
        ad, gri, gt = veri[i]
        tah = maske_yap(yanitlar[i], esikler[p], ma)
        f1t = degerlendir(tah, gt)["f1_tol"]
        for c, (im, bas) in enumerate([(gri, ad[:18]), (gt, "gerçek maske"), (tah, f"ridge (F1 tol {f1t:.2f})")]):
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