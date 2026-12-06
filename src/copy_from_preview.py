"""Önizlemede gördüğün numaralara göre görüntüleri data/raw/aircraft_incoming/<sinif>/ altına kopyalar.

Kullanım:
  python src/copy_from_preview.py corrosion 7 9 10 12 16 22 23
  python src/copy_from_preview.py paint-off 4 8 10 --alt mauris     (ayrı kaynak: data/raw/aircraft_incoming/mauris/paint-off/)

Numaralar, en son üretilen docs/aircraft_candidates_<sinif>.csv dosyasındaki 'no' sütunudur
(önizleme sayfasında gördüğün numara). Liste CSV'den okunduğu için, başka bir sınıfı kopyalamak
numaraları kaydırmaz. Hiçbir dosya silinmez ya da üzerine yazılmaz.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

args = sys.argv[1:]
alt = None
if "--alt" in args:
    i = args.index("--alt")
    if i + 1 >= len(args):
        raise SystemExit("--alt için bir ad ver (örnek: --alt mauris)")
    alt = args[i + 1]
    args = args[:i] + args[i + 2:]
if len(args) < 2:
    raise SystemExit("Kullanım: python src/copy_from_preview.py SINIF NO NO NO ... [--alt AD]")
sinif = args[0]
nolar = [int(x) for x in args[1:]]

csv_yol = ROOT / "docs" / f"aircraft_candidates_{sinif}.csv"
if not csv_yol.exists():
    raise SystemExit(f"Önizleme listesi yok: {csv_yol}\nÖnce list_aircraft_candidates.py ile önizleme üret.")
liste = pd.read_csv(csv_yol, encoding="utf-8-sig").set_index("no")

hedef = ROOT / "data" / "raw" / "aircraft_incoming" / (alt or "") / sinif
hedef.mkdir(parents=True, exist_ok=True)

kopyalanan = 0
for n in nolar:
    if n not in liste.index:
        print(f"  no {n}: listede yok, atlandı")
        continue
    kaynak = Path(liste.loc[n, "yol"])
    if not kaynak.exists():
        print(f"  no {n}: dosya bulunamadı -> {kaynak}")
        continue
    hedef_dosya = hedef / kaynak.name
    if hedef_dosya.exists():
        print(f"  no {n}: zaten var, atlandı  ({kaynak.name.split('.rf.')[0]})")
        continue
    shutil.copy2(kaynak, hedef_dosya)
    print(f"  no {n:>2}: {kaynak.name.split('.rf.')[0]}  (seri {liste.loc[n, 'seri']})")
    kopyalanan += 1
print(f"{kopyalanan} görüntü kopyalandı -> {hedef}")