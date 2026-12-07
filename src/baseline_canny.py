"""H2 taban çizgisi: Crack500 doğrulama (val) kümesinde yalnızca Canny kenar tespiti.

Çalıştır:  python src/baseline_canny.py
Ayar dene: python src/baseline_canny.py --low 30 --high 90

Her görüntü: ön işleme (preprocess.py) -> Canny -> gerçek maskeyle ölçüm (metrics.py).
Çıktı:
  results/h2_canny_val.csv            görüntü başına sayılar
  docs/h2_canny_ornek.png             6 örnek: görüntü | gerçek maske | Canny çıktısı
Bu betik yalnızca val kümesini okur; test kümesine dokunmaz.
"""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import degerlendir, toplu_ozet
from preprocess import preprocess, preprocess_mask

ROOT = Path(__file__).resolve().parents[1]
VERI = ROOT / "data" / "raw" / "crack500" / "CRACK500"
LISTE = ROOT / "data" / "splits" / "crack500_val.txt"
CIKTI_CSV = ROOT / "results" / "h2_canny_val.csv"
ORNEK_PNG = ROOT / "docs" / "h2_canny_ornek.png"


def canny_maske(gri, low, high):
    """Canny kenar haritası; 0/1 uint8 döndürür."""
    return (cv2.Canny(gri, low, high) > 0).astype(np.uint8)


def listeyi_oku():
    """Her satır: 'valcrop/ad.jpg valcrop/ad.png' (görüntü, maske)."""
    cift = []
    for satir in LISTE.read_text(encoding="utf-8-sig").splitlines():
        parca = satir.split()
        if len(parca) == 2:
            cift.append((VERI / parca[0], VERI / parca[1]))
    return cift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low", type=int, default=50, help="Canny alt eşik")
    ap.add_argument("--high", type=int, default=150, help="Canny üst eşik")
    ap.add_argument("--sinir", type=int, default=0, help="yalnızca ilk N görüntü (hızlı deneme)")
    a = ap.parse_args()

    cift = listeyi_oku()
    if a.sinir:
        cift = cift[:a.sinir]
    print(f"Val görüntü: {len(cift)}  |  Canny eşikleri: {a.low}/{a.high}")

    sonuclar, satirlar, ornekler = [], [], []
    for i, (yg, ym) in enumerate(cift):
        img = cv2.imread(str(yg), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(ym), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            raise FileNotFoundError(f"{yg} veya {ym} okunamadı")
        gri = preprocess(img)
        gt = preprocess_mask(gt)
        tahmin = canny_maske(gri, a.low, a.high)
        s = degerlendir(tahmin, gt)
        sonuclar.append(s)
        satirlar.append({"dosya": yg.name, **{k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()}})
        if i % max(1, len(cift) // 6) == 0 and len(ornekler) < 6:
            ornekler.append((yg.name, gri, gt, tahmin, s["f1_tol"]))

    CIKTI_CSV.parent.mkdir(exist_ok=True)
    with open(CIKTI_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    fig, ax = plt.subplots(len(ornekler), 3, figsize=(9, 2.4 * len(ornekler)))
    ax = np.atleast_2d(ax)
    for r, (ad, gri, gt, tah, f1t) in enumerate(ornekler):
        for c, (im, bas) in enumerate([(gri, ad[:18]), (gt, "gerçek maske"), (tah, f"Canny (F1 tol {f1t:.2f})")]):
            ax[r, c].imshow(im, cmap="gray")
            ax[r, c].set_title(bas, fontsize=7)
            ax[r, c].axis("off")
    fig.tight_layout()
    ORNEK_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(ORNEK_PNG, dpi=80)

    o = toplu_ozet(sonuclar)
    print(f"\nÇatlaklı görüntü: {o['n_catlakli']} / {o['n']}")
    print(f"{'':22s}{'F1':>8s}{'IoU':>8s}{'F1 (2px tol)':>14s}")
    print(f"{'Ortalama (görüntü)':22s}{o['ortalama_f1']:8.3f}{o['ortalama_iou']:8.3f}{o['ortalama_f1_tol']:14.3f}")
    print(f"{'Birleşik (piksel)':22s}{o['birlesik_f1']:8.3f}{o['birlesik_iou']:8.3f}{o['birlesik_f1_tol']:14.3f}")
    print("Yazıldı:", CIKTI_CSV)
    print("Yazıldı:", ORNEK_PNG)


if __name__ == "__main__":
    main()