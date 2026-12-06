"""Maskeleri doğrular ve 40 görüntünün özet şeridini üretir.

Çalıştır:  python src/check_masks.py
Çıktı:     docs/masks_overview.png  ve  docs/masks_summary.csv
"""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "raw" / "aircraft_real" / "images"
MASK_DIR = ROOT / "data" / "raw" / "aircraft_real" / "masks"
CSV_YOL = ROOT / "docs" / "aircraft_sources.csv"
OZET_CSV = ROOT / "docs" / "masks_summary.csv"
SEKIL = ROOT / "docs" / "masks_overview.png"

BEKLENEN = {"catlak": 1, "boya": 2, "korozyon": 3, "yok": None}
RENK = {1: (255, 0, 0), 2: (255, 220, 0), 3: (255, 120, 0)}   # RGB

hasar = {}
with open(CSV_YOL, newline="", encoding="utf-8-sig") as f:
    for s in csv.DictReader(f):
        hasar[Path(s["dosya_adi"]).stem] = s["hasar_turu"]

yollar = sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
satirlar, sorunlar, kareler = [], [], []

for yol in yollar:
    ad = yol.stem
    img = cv2.imread(str(yol))
    mask = cv2.imread(str(MASK_DIR / (ad + ".png")), cv2.IMREAD_GRAYSCALE)
    tur = hasar.get(ad, "?")
    if mask is None:
        sorunlar.append(f"{ad}: maske dosyası YOK")
        continue
    h, w = img.shape[:2]
    if mask.shape != (h, w):
        sorunlar.append(f"{ad}: boyut uyuşmuyor görüntü {(h, w)} maske {mask.shape}")
    degerler = sorted(int(v) for v in np.unique(mask))
    if not set(degerler) <= {0, 1, 2, 3}:
        sorunlar.append(f"{ad}: beklenmeyen değerler {degerler}")
    sayim = {k: int((mask == k).sum()) for k in (1, 2, 3)}
    toplam = sum(sayim.values())
    oran = 100.0 * toplam / mask.size
    bekle = BEKLENEN.get(tur)
    if tur == "yok" and toplam != 0:
        sorunlar.append(f"{ad}: hasarsız ama maske dolu ({toplam} piksel)")
    if tur not in ("yok", "?") and toplam == 0:
        sorunlar.append(f"{ad}: hasarlı ({tur}) ama maske BOŞ")
    if bekle and toplam and sayim[bekle] < 0.5 * toplam:
        sorunlar.append(f"{ad}: {tur} bekleniyordu, maskede baskın sınıf farklı {sayim}")
    satirlar.append({"dosya": ad, "hasar_turu": tur, "genislik": w, "yukseklik": h,
                     "catlak_px": sayim[1], "boya_px": sayim[2], "pas_px": sayim[3],
                     "hasar_orani_yuzde": round(oran, 3)})
    kucuk = cv2.cvtColor(cv2.resize(img, (320, int(320 * h / w))), cv2.COLOR_BGR2RGB)
    mk = cv2.resize(mask, (kucuk.shape[1], kucuk.shape[0]), interpolation=cv2.INTER_NEAREST)
    for k, r in RENK.items():
        sec = mk == k
        kucuk[sec] = (0.4 * kucuk[sec] + 0.6 * np.array(r)).astype(np.uint8)
    kareler.append((f"{ad} {tur} %{oran:.2f}", kucuk))

with open(OZET_CSV, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
    w.writeheader()
    w.writerows(satirlar)

sutun = 8
satir_sayi = -(-len(kareler) // sutun)
fig, ax = plt.subplots(satir_sayi, sutun, figsize=(sutun * 2.6, satir_sayi * 2.6))
for a in np.ravel(ax):
    a.axis("off")
for a, (baslik, kare) in zip(np.ravel(ax), kareler):
    a.imshow(kare)
    a.set_title(baslik, fontsize=6)
fig.tight_layout()
fig.savefig(SEKIL, dpi=80)

print(f"Görüntü: {len(yollar)}  |  maske kontrol edilen: {len(satirlar)}")
for tur in ("catlak", "boya", "korozyon", "yok"):
    print(f"  {tur:9s}: {sum(1 for s in satirlar if s['hasar_turu'] == tur)}")
print()
if sorunlar:
    print("SORUNLAR:")
    for s in sorunlar:
        print("  -", s)
else:
    print("Sorun yok.")
print("Yazıldı:", SEKIL)
print("Yazıldı:", OZET_CSV)