"""H2 son ölçüm: Crack500 val (doğrulama) ve test kümesinde.

Çalıştır:
  python src/test_crack500.py          # dondurulmuş klasik ridge hattı
  python src/test_crack500.py --unet   # Crack500'de eğitilmiş U-Net (ResNet34)

Ayarlar val kümesinde seçildi ve BURADA SABİTLENDİ; bu betik ayar yapmaz.
Test kümesi her yöntem için yalnızca bir kez ölçülür: sonuç CSV'si varsa betik durur
(bilerek tekrar ölçmek için --tekrar; bu durumda raporda yazmalısın).
Klasik hatta eşik, val'den alınan MUTLAK değerdir (test üzerinde yüzdelik hesaplanmaz).

"Temiz test": Crack500'ün resmi bölünmesinde bazı test kırpıntıları, eğitim/val ile
aynı fotoğraftan geliyor (dosya adı öneki = tarih_saat). U-Net eğitimde bu fotoğrafları
gördüğü için, ana sonuç olarak bu kırpıntılar çıkarılmış "temiz" alt küme verilir.
"""
import argparse
import csv
from pathlib import Path

import cv2

import ridge_crack
from baseline_canny import VERI
from metrics import bootstrap_ci, degerlendir, toplu_ozet
from morph_crack import maske_yap
from preprocess import preprocess, preprocess_mask

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
CIKTI = {"klasik": ROOT / "results" / "h2_test_crack500.csv",
         "unet": ROOT / "results" / "h2_test_crack500_unet.csv"}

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


def foto(ad):
    """Kırpıntının geldiği fotoğraf: dosya adının ilk iki parçası (tarih_saat)."""
    return "_".join(Path(ad).name.split("_")[:2])


def olc(cift, yontem):
    ridge_crack.SIGMALAR = SIGMALAR
    if yontem == "unet":
        import unet_crack
    sonuc = []
    for i, (yg, ym) in enumerate(cift, 1):
        img = cv2.imread(str(yg), cv2.IMREAD_COLOR)
        gt = preprocess_mask(cv2.imread(str(ym), cv2.IMREAD_GRAYSCALE))
        if yontem == "klasik":
            tah = maske_yap(ridge_crack.ridge_yaniti(preprocess(img)), ESIK, MIN_ALAN)
        else:
            tah = unet_crack.tahmin(img)
            if tah.shape != gt.shape:
                tah = cv2.resize(tah, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        s = degerlendir(tah, gt)
        s["dosya"] = yg.name
        sonuc.append(s)
        if i % 200 == 0:
            print(f"  ... {i}/{len(cift)}", flush=True)
    return sonuc


def yazdir(ad, sonuc, ci=False):
    o = toplu_ozet(sonuc)
    satir = (f"{ad:11s} n={o['n']:4d}   F1 {o['birlesik_f1']:.3f}   IoU {o['birlesik_iou']:.3f}   "
             f"F1 (2px tol) {o['birlesik_f1_tol']:.3f}   | görüntü ortalaması: F1 tol {o['ortalama_f1_tol']:.3f}")
    print(satir)
    if ci:
        a, b = bootstrap_ci(sonuc, "birlesik_f1_tol")
        c, d = bootstrap_ci(sonuc, "birlesik_f1")
        print(f"{'':11s} %95 GA: F1 {c:.3f}-{d:.3f}   F1 tol {a:.3f}-{b:.3f}")
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", action="store_true", help="klasik hat yerine U-Net'i ölç")
    ap.add_argument("--tekrar", action="store_true", help="test'i ikinci kez ölç (raporda belirt)")
    a = ap.parse_args()
    yontem = "unet" if a.unet else "klasik"
    cikti = CIKTI[yontem]
    if cikti.exists() and not a.tekrar:
        raise SystemExit(f"Test bu yöntem için zaten ölçüldü ({cikti.name}). Tekrar için: --tekrar")

    if yontem == "klasik":
        print(f"Klasik hat. Ayarlar: sigma {SIGMALAR}, eşik {ESIK}, min_alan {MIN_ALAN}\n")
    else:
        print("U-Net (ResNet34), model: models/unet_crack500_best.pt, eşik 0.5\n")

    yazdir("val", olc(oku("crack500_val.txt"), yontem))   # tekrar üretilebilirlik kontrolü
    test = olc(oku("crack500_test.txt"), yontem)

    egitim_foto = {foto(yg) for ad in ("crack500_train.txt", "crack500_val.txt") for yg, _ in oku(ad)}
    for s in test:
        s["temiz"] = int(foto(s["dosya"]) not in egitim_foto)
    temiz = [s for s in test if s["temiz"]]
    print(f"\nTest: {len(test)} kırpıntı; eğitim/val ile aynı fotoğraftan olanlar çıkarılınca: {len(temiz)}")
    yazdir("test (tümü)", test, ci=True)
    yazdir("test (temiz)", temiz, ci=True)

    cikti.parent.mkdir(exist_ok=True)
    with open(cikti, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(test[0].keys()))
        w.writeheader()
        for s in test:
            w.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()})
    print("Yazıldı:", cikti)


if __name__ == "__main__":
    main()