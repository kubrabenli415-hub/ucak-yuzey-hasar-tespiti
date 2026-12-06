"""aircraft_incoming klasöründeki görüntüleri, dosya adlarıyla birlikte büyük önizleme sayfasına dizer.

Kullanım:
  python src/make_incoming_sheet.py crack
  python src/make_incoming_sheet.py corrosion

Çıktı: docs/incoming_<sinif>.png  (3 sütun, her görüntünün üstünde kısa ad)
Etiket kutusu çizilmez, görüntünün kendisini görürsün.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png"}
SUT = 3

if len(sys.argv) != 2:
    raise SystemExit("Kullanım: python src/make_incoming_sheet.py SINIF")
sinif = sys.argv[1]
klasor = ROOT / "data" / "raw" / "aircraft_incoming" / sinif
dosyalar = sorted(p for p in klasor.glob("*") if p.suffix.lower() in IMG_EXT)
if not dosyalar:
    raise SystemExit(f"Görüntü yok: {klasor}")

sat = (len(dosyalar) + SUT - 1) // SUT
fig, ek = plt.subplots(sat, SUT, figsize=(5.2 * SUT, 5.0 * sat))
ek = ek.ravel()
for ax in ek:
    ax.axis("off")
for i, (ax, p) in enumerate(zip(ek, dosyalar), start=1):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    olcek = 700 / max(h, w)
    if olcek < 1:
        im = cv2.resize(im, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA)
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    kisa = p.name.split(".rf.")[0]
    kisa = kisa if len(kisa) <= 30 else kisa[:27] + "..."
    ax.set_title(f"{i:02d}  {kisa}\n{w}x{h}", fontsize=9)
fig.suptitle(f"{sinif}: {len(dosyalar)} görüntü ({klasor.name})", fontsize=12)
plt.tight_layout()
ad_son = sinif.replace("/", "_").replace("\\", "_")   # alt klasörlü adlar için (mauris/crack -> mauris_crack)
cikti = ROOT / "docs" / f"incoming_{ad_son}.png"
plt.savefig(cikti, dpi=90)
plt.close(fig)
print(f"Kaydedildi: {cikti}  ({len(dosyalar)} görüntü)")