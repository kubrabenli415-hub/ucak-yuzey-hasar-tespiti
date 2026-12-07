"""Canny eşik ve yumuşatma ayarı: Crack500 val kümesinde küçük bir ızgara denemesi.

Çalıştır:  python src/tune_canny.py

Her (sigma, düşük eşik, yüksek eşik) birleşimi val kümesinin tamamında ölçülür.
sigma = Canny'den önce uygulanan ek Gauss yumuşatması (0 = yok); asfalt dokusunu bastırmak içindir.
Çıktı: results/h2_canny_tuning_val.csv ve ekranda en iyi 8 satır + taban çizgisi.
Yalnızca val kümesi kullanılır; test kümesine dokunulmaz.
"""
import csv
from pathlib import Path

import cv2
import numpy as np

from baseline_canny import listeyi_oku
from metrics import degerlendir, toplu_ozet
from preprocess import preprocess, preprocess_mask

ROOT = Path(__file__).resolve().parents[1]
CIKTI = ROOT / "results" / "h2_canny_tuning_val.csv"

SIGMALAR = [0.0, 1.5, 3.0]
ESIKLER = [(10, 30), (20, 60), (30, 90), (50, 150), (80, 200), (120, 250)]


def canny(gri, sigma, low, high):
    if sigma > 0:
        gri = cv2.GaussianBlur(gri, (0, 0), sigmaX=sigma)
    return (cv2.Canny(gri, low, high) > 0).astype(np.uint8)


def main():
    veri = []
    for yg, ym in listeyi_oku():
        gri = preprocess(cv2.imread(str(yg), cv2.IMREAD_COLOR))
        gt = preprocess_mask(cv2.imread(str(ym), cv2.IMREAD_GRAYSCALE))
        veri.append((gri, gt))
    print(f"Val görüntü: {len(veri)}  |  deneme sayısı: {len(SIGMALAR) * len(ESIKLER)}")

    satirlar = []
    for sigma in SIGMALAR:
        for low, high in ESIKLER:
            ozet = toplu_ozet([degerlendir(canny(g, sigma, low, high), m) for g, m in veri])
            satirlar.append({"sigma": sigma, "low": low, "high": high,
                             "birlesik_f1": round(ozet["birlesik_f1"], 4),
                             "birlesik_iou": round(ozet["birlesik_iou"], 4),
                             "birlesik_f1_tol": round(ozet["birlesik_f1_tol"], 4),
                             "ortalama_f1_tol": round(ozet["ortalama_f1_tol"], 4)})
            print(f"  sigma {sigma:<3} esik {low:>3}/{high:<3} -> F1 tol {ozet['birlesik_f1_tol']:.3f}")

    CIKTI.parent.mkdir(exist_ok=True)
    with open(CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    sirali = sorted(satirlar, key=lambda s: s["birlesik_f1_tol"], reverse=True)
    print("\nEn iyi 8 (birleşik F1, 2 px toleranslı sıralı):")
    print(f"{'sigma':>6}{'low':>6}{'high':>6}{'F1':>8}{'IoU':>8}{'F1 tol':>9}")
    for s in sirali[:8]:
        print(f"{s['sigma']:>6}{s['low']:>6}{s['high']:>6}{s['birlesik_f1']:>8.3f}{s['birlesik_iou']:>8.3f}{s['birlesik_f1_tol']:>9.3f}")
    taban = next(s for s in satirlar if s["sigma"] == 0.0 and (s["low"], s["high"]) == (50, 150))
    print(f"\nTaban çizgisi (sigma 0, 50/150): F1 {taban['birlesik_f1']:.3f}  IoU {taban['birlesik_iou']:.3f}  F1 tol {taban['birlesik_f1_tol']:.3f}")
    print("Yazıldı:", CIKTI)


if __name__ == "__main__":
    main()