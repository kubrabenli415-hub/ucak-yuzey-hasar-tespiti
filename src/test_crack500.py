"""H2 son ölçüm: dondurulmuş ridge hattı, Crack500 val (doğrulama) ve test kümesinde.

Çalıştır:  python src/test_crack500.py

Ayarlar val kümesinde seçildi ve BURADA SABİTLENDİ; bu betik ayar yapmaz.
Test kümesi yalnızca bir kez ölçülür: results/h2_test_crack500.csv varsa betik durur
(bilerek tekrar ölçmek için --tekrar; bu durumda raporda yazmalısın).
Eşik, val'den alınan MUTLAK değerdir (test üzerinde yüzdelik hesaplanmaz).
"""
import argparse
import csv
from pathlib import Path

import cv2

import ridge_crack
from baseline_canny import VERI
from metrics import degerlendir, toplu_ozet
from morph_crack import maske_yap
from preprocess import preprocess, preprocess_mask

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
CIKTI = ROOT / "results" / "h2_test_crack500.csv"

# --- dondurulmuş ayarlar (val'de seçildi) ---
SIGMALAR = [2.0, 3.0, 4.0, 6.0, 9.0, 12.0, 16.0]
ESIK = 22.66            # val'de yüzdelik 88'e karşılık gelen ridge yanıtı
MIN_ALAN = 800
# --------------------------------------------


def oku(liste_adi):
    cift = []
    for satir in (SPLITS / liste_adi).read_text(encoding="utf-8-sig").splitlines():
        p = satir.split()
        if len(p) == 2:
            cift.append((VERI / p[0], VERI / p[1]))
    return cift


def olc(cift):
    ridge_crack.SIGMALAR = SIGMALAR
    sonuc = []
    for yg, ym in cift:
        gri = preprocess(cv2.imread(str(yg), cv2.IMREAD_COLOR))
        gt = preprocess_mask(cv2.imread(str(ym), cv2.IMREAD_GRAYSCALE))
        tah = maske_yap(ridge_crack.ridge_yaniti(gri), ESIK, MIN_ALAN)
        s = degerlendir(tah, gt)
        s["dosya"] = yg.name
        sonuc.append(s)
    return sonuc


def yazdir(ad, sonuc):
    o = toplu_ozet(sonuc)
    print(f"{ad:6s} n={o['n']:4d}   F1 {o['birlesik_f1']:.3f}   IoU {o['birlesik_iou']:.3f}   "
          f"F1 (2px tol) {o['birlesik_f1_tol']:.3f}   | görüntü ortalaması: F1 tol {o['ortalama_f1_tol']:.3f}")
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekrar", action="store_true", help="test'i ikinci kez ölç (raporda belirt)")
    a = ap.parse_args()
    if CIKTI.exists() and not a.tekrar:
        raise SystemExit(f"Test zaten ölçüldü ({CIKTI.name}). Tekrar ölçmek için: --tekrar")

    print(f"Ayarlar: sigma {SIGMALAR}, eşik {ESIK}, min_alan {MIN_ALAN}\n")
    yazdir("val", olc(oku("crack500_val.txt")))      # tekrar üretilebilirlik kontrolü
    test = olc(oku("crack500_test.txt"))
    yazdir("test", test)

    CIKTI.parent.mkdir(exist_ok=True)
    alanlar = [k for k in test[0].keys()]
    with open(CIKTI, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        for s in test:
            w.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()})
    print("Yazıldı:", CIKTI)


if __name__ == "__main__":
    main()