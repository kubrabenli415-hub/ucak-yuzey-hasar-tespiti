"""100 görüntülük test setini toplar: 40 gerçek uçak + 60 sentetik.

Çalıştır:  python src/make_test_set.py

Çıktı:
  data/test/images/test_001.(jpg|png) ...
  data/test/masks/test_001.png ...            (0 arka plan, 1 çatlak, 2 boya/kabarma, 3 korozyon)
  data/test/test_manifest.csv                 (kaynak, sınıf, görünürlük, köken dosya...)
  docs/test_set_summary.md                    (sayılar ve sızıntı kontrolü)

Sızıntı kontrolü: sentetik görüntülerin tabanı olan fotoğraflar, gerçek test görüntülerinden
farklı dosyalar olmalı; aynı çekim dakikasından olanlar uyarı olarak listelenir.
"""
import csv
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL_IMG = ROOT / "data" / "raw" / "aircraft_real" / "images"
REAL_MSK = ROOT / "data" / "raw" / "aircraft_real" / "masks"
SYN_IMG = ROOT / "data" / "synthetic" / "images"
SYN_MSK = ROOT / "data" / "synthetic" / "masks"
SOURCES = ROOT / "docs" / "aircraft_sources.csv"
SYN_META = ROOT / "data" / "synthetic" / "synthetic_metadata.csv"
OUT_IMG = ROOT / "data" / "test" / "images"
OUT_MSK = ROOT / "data" / "test" / "masks"
MANIFEST = ROOT / "data" / "test" / "test_manifest.csv"
OZET = ROOT / "docs" / "test_set_summary.md"

SINIF_TR = {"catlak": "catlak", "boya": "boya", "korozyon": "korozyon", "yok": "hasarsiz"}


def oku(yol):
    with open(yol, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def seri_anahtari(ad):
    """IMG_20230513_101246_jpg.rf.xxxx -> 20230513_1012 (tarih + dakika); yoksa dosya adı."""
    m = re.search(r"(20\d{6})_(\d{4})\d{2}", ad)
    return f"{m.group(1)}_{m.group(2)}" if m else ad


def main():
    if OUT_IMG.exists():
        shutil.rmtree(OUT_IMG)
    if OUT_MSK.exists():
        shutil.rmtree(OUT_MSK)
    OUT_IMG.mkdir(parents=True)
    OUT_MSK.mkdir(parents=True)

    kaynaklar = oku(SOURCES)
    gercek = sorted((s for s in kaynaklar if s["tur"] != "temiz_zemin"), key=lambda s: s["dosya_adi"])
    taban = [s for s in kaynaklar if s["tur"] == "temiz_zemin"]
    sentetik = oku(SYN_META)

    satirlar, no = [], 0
    for s in gercek:
        ad = Path(s["dosya_adi"]).stem
        src_img = next(REAL_IMG.glob(ad + ".*"))
        no += 1
        yeni = f"test_{no:03d}"
        shutil.copy2(src_img, OUT_IMG / (yeni + src_img.suffix.lower()))
        shutil.copy2(REAL_MSK / (ad + ".png"), OUT_MSK / (yeni + ".png"))
        satirlar.append({"id": yeni, "kaynak": "gercek", "dosya": yeni + src_img.suffix.lower(),
                         "maske": yeni + ".png", "sinif": SINIF_TR[s["hasar_turu"]],
                         "gorunurluk": "gercek", "koken": ad, "orijinal_dosya": s["orijinal_dosya"],
                         "veri_seti": s["kaynak_adi"]})
    for s in sentetik:
        ad = Path(s["dosya"]).stem
        no += 1
        yeni = f"test_{no:03d}"
        shutil.copy2(SYN_IMG / s["dosya"], OUT_IMG / (yeni + ".png"))
        shutil.copy2(SYN_MSK / s["dosya"], OUT_MSK / (yeni + ".png"))
        satirlar.append({"id": yeni, "kaynak": "sentetik", "dosya": yeni + ".png",
                         "maske": yeni + ".png", "sinif": s["varyant"],
                         "gorunurluk": s["gorunurluk"], "koken": ad, "orijinal_dosya": s["taban"],
                         "veri_seti": "sentetik (taban: Aircraft-Skin-Defects)"})

    with open(MANIFEST, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    gercek_orijinal = {s["orijinal_dosya"] for s in gercek}
    taban_orijinal = {s["orijinal_dosya"] for s in taban}
    ayni_dosya = sorted(gercek_orijinal & taban_orijinal)
    gercek_seri = Counter(seri_anahtari(s["orijinal_dosya"]) for s in gercek)
    ayni_seri = sorted({seri_anahtari(t) for t in taban_orijinal if seri_anahtari(t) in gercek_seri})

    sinif_say = Counter((s["kaynak"], s["sinif"]) for s in satirlar)
    satir_md = ["# Test seti özeti", "",
                f"Toplam: {len(satirlar)} (gerçek {sum(1 for s in satirlar if s['kaynak'] == 'gercek')}, "
                f"sentetik {sum(1 for s in satirlar if s['kaynak'] == 'sentetik')})", "",
                "| kaynak | sınıf | adet |", "|---|---|---|"]
    for (k, c), n in sorted(sinif_say.items()):
        satir_md.append(f"| {k} | {c} | {n} |")
    zayif = sum(1 for s in satirlar if s["gorunurluk"] == "zayif")
    satir_md += ["", f"Zayıf görünürlüklü sentetik görüntü: {zayif}", "", "## Sızıntı kontrolü", "",
                 f"- Taban fotoğrafı ile gerçek test görüntüsü aynı dosya mı: "
                 f"{'EVET: ' + ', '.join(ayni_dosya) if ayni_dosya else 'hayır (0 çakışma)'}",
                 f"- Aynı çekim dakikasından taban/gerçek çifti: "
                 f"{', '.join(ayni_seri) if ayni_seri else 'yok'}", ""]
    OZET.write_text("\n".join(satir_md), encoding="utf-8")

    print(f"Test seti: {len(satirlar)} görüntü -> {OUT_IMG}")
    for (k, c), n in sorted(sinif_say.items()):
        print(f"  {k:9s} {c:9s}: {n}")
    print(f"Zayıf görünürlük (sentetik): {zayif}")
    print("Sızıntı - aynı dosya:", ayni_dosya or "yok")
    print("Sızıntı - aynı çekim dakikası:", ayni_seri or "yok")
    print("Yazıldı:", MANIFEST)
    print("Yazıldı:", OZET)


if __name__ == "__main__":
    main()