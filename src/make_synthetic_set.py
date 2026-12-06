"""Gerçek uçak temiz tabanlarına sentetik hasar ekleyerek 60 görüntülük sentetik test kümesi üretir.

Çalıştır:  python src/make_synthetic_set.py

Girdi : data/raw/aircraft_clean/*.jpg   (hasarsız taban görüntüleri, import_aircraft.py ile alınmış)
Çıktı : data/synthetic/images/syn_NNN.png
        data/synthetic/masks/syn_NNN.png      (0 arka plan, 1 çatlak, 2 kabarma, 3 korozyon)
        data/synthetic/synthetic_metadata.csv (taban, varyant, seed, piksel sayıları, görünürlük)
        docs/synthetic_overview.png           (60 görüntünün özet şeridi)

Her tabana 12 hasar eklenir: 3 çatlak, 3 kabarma, 3 korozyon, 3 karma. 5 taban x 12 = 60.
Görünürlük ölçüsü: hasar piksellerinin gri ortalaması ile hemen çevresindeki halkanın gri
ortalaması arasındaki fark (kontrast) ve hasarın görüntüye oranı. Zayıf olanlar işaretlenir.
"""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inject_defects import inject, CRACK, BLISTER, CORROSION

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "raw" / "aircraft_clean"
OUT_IMG = ROOT / "data" / "synthetic" / "images"
OUT_MSK = ROOT / "data" / "synthetic" / "masks"
META = ROOT / "data" / "synthetic" / "synthetic_metadata.csv"
SEKIL = ROOT / "docs" / "synthetic_overview.png"

SEED = 2026
MAX_KENAR = 1024          # taban görüntü bu kenara küçültülür (hız ve tutarlılık için)
VARYANT_ADI = ["catlak", "kabarma", "korozyon", "karma"]
VARYANT_TUR = {
    "catlak": [CRACK],
    "kabarma": [BLISTER],
    "korozyon": [CORROSION],
    "karma": [CORROSION, BLISTER, CRACK],
}
TEKRAR = 3                # her varyanttan tabana kaç görüntü
MIN_ALAN = 0.0003         # hasar alanı oranı bundan küçükse yeniden dene
MIN_KONTRAST = 4.0        # gri düzey farkı bundan küçükse "zayif" işaretle
DENEME = 6


def gorunurluk(img, mask):
    """(alan_orani, kontrast): hasar ile çevresi arasındaki gri düzey farkı."""
    hasar = mask > 0
    alan = hasar.mean()
    if not hasar.any():
        return 0.0, 0.0
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = max(3, int(0.02 * max(mask.shape)))
    halka = cv2.dilate(hasar.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    halka &= ~hasar
    if not halka.any():
        return float(alan), 0.0
    return float(alan), float(abs(gri[hasar].mean() - gri[halka].mean()))


def main():
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    OUT_MSK.mkdir(parents=True, exist_ok=True)
    tabanlar = sorted(p for p in CLEAN.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not tabanlar:
        raise SystemExit(f"Taban görüntü yok: {CLEAN}")
    print(f"Taban görüntü: {len(tabanlar)}  |  hedef: {len(tabanlar) * len(VARYANT_ADI) * TEKRAR}")

    satirlar, kareler, no = [], [], 0
    for ti, yol in enumerate(tabanlar):
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(yol)
        h, w = img.shape[:2]
        olcek = min(1.0, MAX_KENAR / max(h, w))
        if olcek < 1.0:
            img = cv2.resize(img, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA)
        for vi, ad in enumerate(VARYANT_ADI):
            for tk in range(TEKRAR):
                for deneme in range(DENEME):
                    seed = SEED + 100000 * ti + 1000 * vi + 10 * tk + deneme
                    out, label = inject(img, VARYANT_TUR[ad], np.random.default_rng(seed))
                    alan, kontrast = gorunurluk(out, label)
                    if alan >= MIN_ALAN:
                        break
                no += 1
                dosya = f"syn_{no:03d}.png"
                cv2.imwrite(str(OUT_IMG / dosya), out)
                cv2.imwrite(str(OUT_MSK / dosya), label.astype(np.uint8))
                satirlar.append({
                    "dosya": dosya, "taban": yol.name, "varyant": ad, "seed": seed,
                    "catlak_px": int((label == 1).sum()), "kabarma_px": int((label == 2).sum()),
                    "korozyon_px": int((label == 3).sum()),
                    "alan_orani": round(alan, 5), "kontrast": round(kontrast, 2),
                    "gorunurluk": "zayif" if (alan < MIN_ALAN or kontrast < MIN_KONTRAST) else "iyi",
                })
                kucuk = cv2.cvtColor(cv2.resize(out, (256, int(256 * out.shape[0] / out.shape[1]))),
                                     cv2.COLOR_BGR2RGB)
                mk = cv2.resize(label, (kucuk.shape[1], kucuk.shape[0]), interpolation=cv2.INTER_NEAREST)
                kenar = cv2.morphologyEx((mk > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
                kucuk[kenar] = (255, 0, 0)
                kareler.append((f"{dosya[:-4]} {ad} {satirlar[-1]['gorunurluk']}", kucuk))
        print(f"  taban {ti + 1}/{len(tabanlar)} tamam ({yol.name[:30]})")

    with open(META, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        wr.writeheader()
        wr.writerows(satirlar)

    sutun = 10
    satir_sayi = -(-len(kareler) // sutun)
    fig, ax = plt.subplots(satir_sayi, sutun, figsize=(sutun * 2.2, satir_sayi * 2.2))
    for a in np.ravel(ax):
        a.axis("off")
    for a, (baslik, kare) in zip(np.ravel(ax), kareler):
        a.imshow(kare)
        a.set_title(baslik, fontsize=5)
    fig.tight_layout()
    fig.savefig(SEKIL, dpi=80)

    zayif = [s["dosya"] for s in satirlar if s["gorunurluk"] == "zayif"]
    print(f"\nÜretilen: {len(satirlar)}  |  zayıf görünürlük: {len(zayif)}")
    for v in VARYANT_ADI:
        alt = [s for s in satirlar if s["varyant"] == v]
        print(f"  {v:9s}: {len(alt)}  (zayıf: {sum(1 for s in alt if s['gorunurluk'] == 'zayif')})")
    if zayif:
        print("Zayıf:", ", ".join(zayif))
    print("Yazıldı:", META)
    print("Yazıldı:", SEKIL)


if __name__ == "__main__":
    main()