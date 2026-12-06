"""Seçilen uçak görüntülerini projeye aktarır ve kaynak/lisans tablosunu doldurur.
Her çalıştırmada TEK kaynaktan ve TEK hasar türünden bir klasör aktarılır.
Tablo: docs/aircraft_sources.csv
"""
import argparse
import csv
import shutil
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_YOL = ROOT / "docs" / "aircraft_sources.csv"
HEDEF = {
    "gercek_hasarli": (ROOT / "data" / "raw" / "aircraft_real" / "images", "ucak"),
    "gercek_hasarsiz": (ROOT / "data" / "raw" / "aircraft_real" / "images", "ucak"),
    "temiz_zemin": (ROOT / "data" / "raw" / "aircraft_clean", "temiz"),
}
SUTUNLAR = ["dosya_adi", "kaynak_adi", "kaynak_url", "yazar", "lisans",
            "indirme_tarihi", "orijinal_dosya", "hasar_turu", "tur", "notlar"]
IMG_EXT = {".jpg", ".jpeg", ".png"}

ap = argparse.ArgumentParser()
ap.add_argument("klasor")
ap.add_argument("--kaynak", required=True)
ap.add_argument("--url", required=True)
ap.add_argument("--yazar", required=True)
ap.add_argument("--lisans", required=True)
ap.add_argument("--hasar", required=True, choices=["catlak", "korozyon", "boya", "yok"])
ap.add_argument("--tur", required=True, choices=list(HEDEF))
ap.add_argument("--not", dest="notlar", default="")
a = ap.parse_args()

kaynak_klasor = Path(a.klasor)
if not kaynak_klasor.is_dir():
    raise SystemExit(f"Klasör bulunamadı: {kaynak_klasor}")
if a.tur == "gercek_hasarsiz" and a.hasar != "yok":
    raise SystemExit("gercek_hasarsiz için --hasar yok olmalı")
if a.tur == "gercek_hasarli" and a.hasar == "yok":
    raise SystemExit("gercek_hasarli için --hasar catlak/korozyon/boya olmalı")

satirlar = []
if CSV_YOL.exists():
    with open(CSV_YOL, newline="", encoding="utf-8-sig") as f:
        satirlar = list(csv.DictReader(f))
CSV_YOL.parent.mkdir(parents=True, exist_ok=True)

var_olan = {(s["kaynak_adi"], s["orijinal_dosya"]) for s in satirlar}
hedef_klasor, onek = HEDEF[a.tur]
hedef_klasor.mkdir(parents=True, exist_ok=True)


def sonraki_no(onek):
    nolar = [int(s["dosya_adi"].split("_")[1].split(".")[0])
             for s in satirlar if s["dosya_adi"].startswith(onek + "_")]
    return max(nolar, default=0) + 1


eklenen, atlanan = 0, 0
for yol in sorted(kaynak_klasor.iterdir()):
    if yol.suffix.lower() not in IMG_EXT:
        continue
    if (a.kaynak, yol.name) in var_olan:
        atlanan += 1
        continue
    yeni_ad = f"{onek}_{sonraki_no(onek):03d}{yol.suffix.lower()}"
    shutil.copy2(yol, hedef_klasor / yeni_ad)
    satirlar.append({"dosya_adi": yeni_ad, "kaynak_adi": a.kaynak, "kaynak_url": a.url,
                     "yazar": a.yazar, "lisans": a.lisans,
                     "indirme_tarihi": date.today().isoformat(),
                     "orijinal_dosya": yol.name, "hasar_turu": a.hasar,
                     "tur": a.tur, "notlar": a.notlar})
    eklenen += 1

with open(CSV_YOL, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=SUTUNLAR)
    w.writeheader()
    w.writerows(satirlar)

print(f"Eklenen: {eklenen}  |  zaten vardı (atlandı): {atlanan}")
print(f"Hedef: {hedef_klasor}")
print(f"Tablo toplamı: {len(satirlar)} satır -> {CSV_YOL}")