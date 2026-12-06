"""COCO etiketli Roboflow dışa aktarımını tarar ve maske çizimi için SADE aday görüntüleri bulur.

Kullanım (1) aday listesi ve önizleme sayfaları:
  python src/list_aircraft_candidates.py KLASOR --siniflar crack corrosion --adet 24

Kullanım (2) beğendiğin adayları seçip kopyalamak (numaralar önizleme sayfasındaki etiketlerdir):
  python src/list_aircraft_candidates.py KLASOR --kopyala crack 3 5 9 12

KLASOR: zip'i çıkardığın klasör (içinde train/valid/test klasörleri ve _annotations.coco.json dosyaları).
Aday = tek sınıflı, az kutulu, kutuları görüntünün makul bir kısmını kaplayan, yeterince büyük görüntü.
Aynı çekim serisinden (aynı dakikadaki fotoğraflar) yalnızca bir aday gösterilir; daha önce kopyalanan, elenen
ya da beklemeye alınan görüntülerin serileri aday listesine alınmaz (data/raw/aircraft_incoming altına bakılır).
Çıktılar: docs/aircraft_candidates_<sinif>.csv ve docs/aircraft_candidates_<sinif>.png
Kopyalar: data/raw/aircraft_incoming/<sinif>/
"""
import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import cv2

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
INCOMING = ROOT / "data" / "raw" / "aircraft_incoming"

# Aday süzgeci (gerekirse değiştir)
MAX_KUTU = 4            # görüntüdeki en çok kutu sayısı
MIN_ALAN, MAX_ALAN = 0.02, 0.50   # kutuların görüntü alanına oranı
MIN_KENAR = 400         # en küçük görüntü kenarı (piksel)
SEED = 42

def seri_anahtari(dosya_adi):
    """Telefon adlarındaki tarih-saatten dakika düzeyinde seri anahtarı üretir; yoksa adın kendisi."""
    govde = dosya_adi.split(".rf.")[0]
    m = re.search(r"(\d{8})_(\d{4})\d{2}", govde)
    return f"{m.group(1)}_{m.group(2)}" if m else govde


def gorulmusler():
    """aircraft_incoming altındaki (elenenler ve beklemedekiler dahil) tüm dosyaların kaynak ve seri anahtarları."""
    kaynaklar, seriler = set(), set()
    if INCOMING.exists():
        for f in INCOMING.rglob("*"):
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                kaynaklar.add(f.name.split(".rf.")[0])
                seriler.add(seri_anahtari(f.name))
    return kaynaklar, seriler


ap = argparse.ArgumentParser()
ap.add_argument("klasor")
ap.add_argument("--siniflar", nargs="+", default=[])
ap.add_argument("--adet", type=int, default=24, help="önizleme sayfasındaki aday sayısı")
ap.add_argument("--kopyala", nargs="+", metavar="SINIF_VE_NUMARALAR",
                help="ilk değer sınıf adı, kalanlar aday numaraları")
a = ap.parse_args()

kok = Path(a.klasor)
if not kok.is_dir():
    raise SystemExit(f"Klasör bulunamadı: {kok}")
jsonlar = sorted(kok.rglob("_annotations.coco.json"))
if not jsonlar:
    raise SystemExit("_annotations.coco.json bulunamadı. COCO formatında mı indirdin?")

# 1) Tüm etiketleri oku
satirlar = []
for jp in jsonlar:
    d = json.loads(jp.read_text(encoding="utf-8"))
    kat = {c["id"]: c["name"] for c in d["categories"]}
    kutular = defaultdict(list)
    for an in d["annotations"]:
        kutular[an["image_id"]].append(an)
    for im in d["images"]:
        W, H = im["width"], im["height"]
        ann = kutular.get(im["id"], [])
        alan = sum(x["bbox"][2] * x["bbox"][3] for x in ann) / (W * H)
        satirlar.append({
            "split": jp.parent.name, "dosya": im["file_name"], "yol": str(jp.parent / im["file_name"]),
            "W": W, "H": H, "n_kutu": len(ann),
            "siniflar": sorted({kat[x["category_id"]] for x in ann}),
            "alan": round(alan, 4),
            "kutular": [(x["bbox"], kat[x["category_id"]]) for x in ann],
            "kaynak_anahtar": im["file_name"].split(".rf.")[0],
            "seri": seri_anahtari(im["file_name"]),
        })
df = pd.DataFrame(satirlar)
print(f"JSON dosyası: {len(jsonlar)}  |  görüntü: {len(df)}  |  kutu: {int(df['n_kutu'].sum())}")

sayac = Counter()
for s in df["siniflar"]:
    for c in s:
        sayac[c] += 1
print("\nSınıf adı -> görüntü sayısı (birden fazla sınıflı görüntü her sınıfta sayılır):")
for ad, n in sayac.most_common():
    print(f"  {ad:<30} {n}")
print(f"Etiketsiz (hasarsız olabilir): {int((df['n_kutu'] == 0).sum())}")


def adaylar(sinif):
    s = sinif.lower()
    gk, gs = gorulmusler()
    m = df[(df["siniflar"].apply(lambda x: len(x) == 1 and x[0].lower() == s))
           & (df["n_kutu"] >= 1) & (df["n_kutu"] <= MAX_KUTU)
           & (df["alan"] >= MIN_ALAN) & (df["alan"] <= MAX_ALAN)
           & (df[["W", "H"]].min(axis=1) >= MIN_KENAR)]
    m = m[~m["kaynak_anahtar"].isin(gk) & ~m["seri"].isin(gs)]   # daha önce görülenleri alma
    m = m.drop_duplicates("kaynak_anahtar")                       # çoğaltılmış kopyaları ele
    idx = list(m.index)
    random.Random(SEED).shuffle(idx)                              # her çalıştırmada aynı sıra
    out = m.loc[idx].drop_duplicates("seri").reset_index(drop=True)   # her seriden tek aday
    out.insert(0, "no", out.index + 1)
    return out


# 2) Kopyalama kipi
if a.kopyala:
    sinif, *nolar = a.kopyala
    ad = adaylar(sinif)
    hedef = INCOMING / sinif
    hedef.mkdir(parents=True, exist_ok=True)
    k = 0
    for n in map(int, nolar):
        if n < 1 or n > len(ad):
            print(f"Geçersiz numara: {n} (1-{len(ad)})")
            continue
        yol = Path(ad.loc[n - 1, "yol"])
        shutil.copy2(yol, hedef / yol.name)
        k += 1
    print(f"{k} görüntü kopyalandı -> {hedef}")
    raise SystemExit

# 3) Aday listesi ve önizleme sayfaları
DOCS.mkdir(exist_ok=True)
for sinif in a.siniflar:
    ad = adaylar(sinif)
    print(f"\n[{sinif}] aday sayısı: {len(ad)}")
    if ad.empty:
        print("  Aday yok. Sınıf adını yukarıdaki listedeki yazımla birebir yaz, ya da süzgeci gevşet.")
        continue
    ad.drop(columns=["kutular", "kaynak_anahtar"]).to_csv(
        DOCS / f"aircraft_candidates_{sinif}.csv", index=False, encoding="utf-8-sig")
    gosterilen = ad.head(a.adet)
    sut = 6
    sat = (len(gosterilen) + sut - 1) // sut
    fig, ek = plt.subplots(sat, sut, figsize=(2.6 * sut, 2.6 * sat))
    ek = ek.ravel() if hasattr(ek, "ravel") else [ek]
    for ax in ek:
        ax.axis("off")
    for ax, (_, r) in zip(ek, gosterilen.iterrows()):
        im = cv2.imread(r["yol"], cv2.IMREAD_COLOR)
        t = max(2, int(max(r["W"], r["H"]) / 200))
        for (x, y, w, h), _ in r["kutular"]:
            cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), t)
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{sinif}_{r['no']:02d}\n{r['seri'][:13]}", fontsize=7)
    fig.suptitle(f"{sinif}: aday önizleme (yeşil kutu = etiket)")
    plt.tight_layout()
    cikti = DOCS / f"aircraft_candidates_{sinif}.png"
    plt.savefig(cikti, dpi=110)
    plt.close(fig)
    print(f"  Kaydedildi: {cikti}")