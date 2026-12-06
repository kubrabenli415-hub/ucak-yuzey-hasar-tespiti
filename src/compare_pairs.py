"""Şüpheli çiftleri yan yana gösterir (aynı yer mi diye bakmak için).

Kullanım (çiftler 'dosyaAdiBasi1,dosyaAdiBasi2' biçiminde, boşlukla ayrılmış):
  python src/compare_pairs.py IMG_20230513_100134,IMG_20230513_100206 IMG_20230511_100741,IMG_20230511_100642

Dosyalar data/raw/aircraft_incoming altında (alt klasörler dahil, _elenen ve _beklet de) ada göre aranır.
Çıktı: docs/pairs.png  (her satır bir çift: solda birinci, sağda ikinci dosya, üstünde klasörü ve adı)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

ROOT = Path(__file__).resolve().parents[1]
INCOMING = ROOT / "data" / "raw" / "aircraft_incoming"
IMG_EXT = {".jpg", ".jpeg", ".png"}

if len(sys.argv) < 2:
    raise SystemExit("Kullanım: python src/compare_pairs.py ONEK1,ONEK2 [ONEK1,ONEK2 ...]")

tum = [p for p in INCOMING.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]


def bul(onek):
    return sorted(p for p in tum if p.name.startswith(onek))


ciftler = [a.split(",") for a in sys.argv[1:]]
for c in ciftler:
    if len(c) != 2:
        raise SystemExit(f"Çift 'ad1,ad2' biçiminde olmalı: {c}")

fig, ek = plt.subplots(len(ciftler), 2, figsize=(10, 5.0 * len(ciftler)), squeeze=False)
for r, (a, b) in enumerate(ciftler):
    for c, onek in enumerate((a, b)):
        ax = ek[r, c]
        ax.axis("off")
        bulunan = bul(onek)
        if not bulunan:
            ax.set_title(f"{onek}\nBULUNAMADI", fontsize=9, color="red")
            continue
        p = bulunan[0]
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        olcek = 800 / max(h, w)
        if olcek < 1:
            im = cv2.resize(im, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA)
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        klasor = p.parent.relative_to(INCOMING).as_posix()
        ax.set_title(f"{klasor}\n{p.name.split('.rf.')[0]}", fontsize=9)
plt.tight_layout()
cikti = ROOT / "docs" / "pairs.png"
plt.savefig(cikti, dpi=80)
plt.close(fig)
print(f"Kaydedildi: {cikti}  ({len(ciftler)} çift)")