"""Uçak "ayar kümesi" adayını (Roboflow COCO Segmentation) inceler. Hiçbir dosyayı değiştirmez.

Çalıştır:  python src/dev_incele.py

Girdi : data/raw/aircraft_dev_incoming/{train,valid,test}/ (görüntüler + _annotations.coco.json)
Yapar :
  1) Sınıfları, etiket sayılarını, poligon var mı yok mu, artırılmış kopya sayısını yazar
  2) Her sınıf için 6 örnek üretir: SOL orijinal fotoğraf, SAĞ yalnızca o sınıfın poligonları
     (docs/dev_sinif_<sinif>.png); o sınıfın alanı büyük olandan başlayıp aralıklı seçilir
  3) Sızıntı kontrolü: bu görüntülerin test setindeki 40 gerçek uçak görüntüsüne ve 5 hasarsız
     tabana benzerliğini (dHash) ölçer; benzer çiftleri docs/dev_sizinti.png'ye çizer
Not: Roboflow'un train/valid/test ayrımı kullanılmaz; kendi ayrımımızı sonra yapacağız.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "raw" / "aircraft_dev_incoming"
TEST_IMG = ROOT / "data" / "test" / "images"
TEST_MAN = ROOT / "data" / "test" / "test_manifest.csv"
CLEAN = ROOT / "data" / "raw" / "aircraft_clean"
DOCS = ROOT / "docs"
SPLITS = ["train", "valid", "test"]
ESIK_HAMMING = 10          # 64 bit dHash'te bu değerin altı "büyük olasılıkla aynı fotoğraf"
RENK = {"Cracks": (0, 120, 255), "Corrosion": (255, 140, 0), "Patches": (0, 200, 0)}   # RGB
SIRALAR = [0, 8, 20, 40, 80, 150]   # sınıf alanına göre sıralı listeden alınacak sıralar


def ozgun_ad(dosya):
    return dosya.split(".rf.")[0]


def dhash(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return (k[:, 1:] > k[:, :-1]).flatten()


def yukle():
    """-> kategoriler {id: ad}, kayitlar [ {split, dosya, yol, ad, polyler: [(kat_id, [poly...])]} ]"""
    kategoriler, kayitlar = {}, []
    for sp in SPLITS:
        yol = DEV / sp / "_annotations.coco.json"
        if not yol.exists():
            continue
        d = json.loads(yol.read_text(encoding="utf-8"))
        for c in d.get("categories", []):
            kategoriler[c["id"]] = c["name"]
        ann = defaultdict(list)
        for a in d.get("annotations", []):
            ann[a["image_id"]].append(a)
        for im in d["images"]:
            kayitlar.append({"split": sp, "dosya": im["file_name"], "yol": DEV / sp / im["file_name"],
                             "ad": ozgun_ad(im["file_name"]), "w": im["width"], "h": im["height"],
                             "ann": ann.get(im["id"], [])})
    return kategoriler, kayitlar


def main():
    kategoriler, kayitlar = yukle()
    if not kayitlar:
        raise SystemExit(f"Etiket dosyası bulunamadı: {DEV}")
    print("Sınıflar:", kategoriler)
    benzersiz = {}
    for k in kayitlar:
        benzersiz.setdefault(k["ad"], k)
    print(f"Toplam görüntü dosyası: {len(kayitlar)}  |  benzersiz orijinal fotoğraf: {len(benzersiz)}")
    for sp in SPLITS:
        s = [k for k in kayitlar if k["split"] == sp]
        print(f"  {sp:6s}: {len(s)} dosya, {len({k['ad'] for k in s})} benzersiz")
    cift_split = [ad for ad in benzersiz if len({k['split'] for k in kayitlar if k['ad'] == ad}) > 1]
    print(f"Birden çok bölümde geçen orijinal: {len(cift_split)}")

    say = Counter()
    gorsel = defaultdict(set)
    poligonsuz = 0
    for k in kayitlar:
        for a in k["ann"]:
            ad = kategoriler.get(a["category_id"], str(a["category_id"]))
            say[ad] += 1
            gorsel[ad].add(k["ad"])
            seg = a.get("segmentation")
            if not (isinstance(seg, list) and seg and len(seg[0]) >= 6):
                poligonsuz += 1
    print("\nSınıf başına etiket sayısı (artırılmış kopyalar dahil) / içeren benzersiz fotoğraf:")
    for ad, n in say.most_common():
        print(f"  {ad:12s}: {n:4d} etiket, {len(gorsel[ad]):3d} fotoğraf")
    print(f"Poligonu olmayan etiket: {poligonsuz}")

    # sınıf başına örnekler: sol orijinal, sağ yalnızca o sınıfın poligonları
    DOCS.mkdir(exist_ok=True)
    for ad in sorted(set(kategoriler.values())):
        idler = {i for i, n in kategoriler.items() if n == ad}
        aday = []
        for k in benzersiz.values():
            a_s = [a for a in k["ann"] if a["category_id"] in idler]
            if a_s:
                aday.append((sum(float(a.get("area", 0)) for a in a_s), k, a_s))
        aday.sort(key=lambda t: -t[0])
        secim = [aday[i] for i in SIRALAR if i < len(aday)]
        if not secim:
            continue
        fig, ax = plt.subplots(len(secim), 2, figsize=(8, 3.8 * len(secim)))
        ax = np.atleast_2d(ax)
        for r, (_, k, a_s) in enumerate(secim):
            img = cv2.cvtColor(cv2.imread(str(k["yol"])), cv2.COLOR_BGR2RGB)
            ust = img.copy()
            for a in a_s:
                for poly in a.get("segmentation", []):
                    if len(poly) >= 6:
                        pts = np.array(poly, np.float32).reshape(-1, 2).astype(np.int32)
                        cv2.fillPoly(ust, [pts], RENK.get(ad, (255, 0, 0)))
            ax[r, 0].imshow(img)
            ax[r, 0].set_title(f"{k['ad'][:26]}  ({img.shape[1]}x{img.shape[0]})", fontsize=7)
            ax[r, 1].imshow(cv2.addWeighted(ust, 0.55, img, 0.45, 0))
            ax[r, 1].set_title(f"{ad}: {len(a_s)} etiket", fontsize=7)
            ax[r, 0].axis("off")
            ax[r, 1].axis("off")
        fig.tight_layout()
        yol = DOCS / f"dev_sinif_{ad}.png"
        fig.savefig(yol, dpi=60)
        plt.close(fig)
        print("Yazıldı:", yol.name)

    # sızıntı kontrolü
    ref = []
    with open(TEST_MAN, newline="", encoding="utf-8-sig") as f:
        for m in csv.DictReader(f):
            if m["kaynak"] == "gercek":
                ref.append(("test:" + m["id"], TEST_IMG / m["dosya"]))
    if CLEAN.exists():
        ref += [("taban:" + p.name[:20], p) for p in sorted(CLEAN.glob("*.jpg"))]
    ref_h = []
    for ad, yol in ref:
        im = cv2.imread(str(yol))
        if im is not None:
            ref_h.append((ad, yol, dhash(im)))
    eslesme = []
    for k in benzersiz.values():
        im = cv2.imread(str(k["yol"]))
        h = dhash(im)
        en = min(((int((h != rh).sum()), rad, ryol) for rad, ryol, rh in ref_h), key=lambda t: t[0])
        if en[0] <= ESIK_HAMMING:
            eslesme.append((en[0], k, en[1], en[2]))
    print(f"\nSızıntı kontrolü: {len(benzersiz)} fotoğraf x {len(ref_h)} referans (40 gerçek test + hasarsız taban)")
    print(f"  Hamming ≤ {ESIK_HAMMING} (büyük olasılıkla aynı fotoğraf): {len(eslesme)}")
    for d, k, rad, _ in sorted(eslesme, key=lambda t: t[0])[:15]:
        print(f"    mesafe {d:2d}: {k['ad'][:32]}  ~  {rad}")
    if eslesme:
        n = min(len(eslesme), 8)
        fig, ax = plt.subplots(n, 2, figsize=(6, 2.6 * n))
        ax = np.atleast_2d(ax)
        for r, (d, k, rad, ryol) in enumerate(sorted(eslesme, key=lambda t: t[0])[:n]):
            ax[r, 0].imshow(cv2.cvtColor(cv2.imread(str(k["yol"])), cv2.COLOR_BGR2RGB))
            ax[r, 0].set_title(f"dev: {k['ad'][:20]} (d={d})", fontsize=6)
            ax[r, 1].imshow(cv2.cvtColor(cv2.imread(str(ryol)), cv2.COLOR_BGR2RGB))
            ax[r, 1].set_title(rad, fontsize=6)
            ax[r, 0].axis("off"); ax[r, 1].axis("off")
        fig.tight_layout()
        fig.savefig(DOCS / "dev_sizinti.png", dpi=70)
        print("Yazıldı: dev_sizinti.png")


def ucak_dev_maskeler(klasor=None, onek=None, kontrol="dev_ucak_maske_kontrol.png"):
    """Roboflow COCO poligonlarindan maske uretir + kontrol sayfasi.
    Varsayilan: ayar kumesi (data/dev_ucak_coco). --maske-yeni: data/yeni_ucak_coco, yalniz `yeni_` goruntuleri."""
    import math
    klasor = klasor or ROOT / "data" / "dev_ucak_coco"
    with open(klasor / "train" / "_annotations.coco.json", encoding="utf-8") as f:
        coco = json.load(f)
    siniflar = {c["id"]: c["name"] for c in coco["categories"]}
    print("Siniflar:", siniflar)
    crack_idler = {i for i, ad in siniflar.items() if ad == "crack"}
    gruplar = {}
    for a in coco["annotations"]:
        if a["category_id"] in crack_idler:
            gruplar.setdefault(a["image_id"], []).append(a)
    (klasor / "masks").mkdir(exist_ok=True)
    kartlar, oranlar = [], []
    for im in coco["images"]:
        if onek and not im["file_name"].startswith(onek):
            continue
        img = cv2.imread(str(klasor / "train" / im["file_name"]))
        h, w = img.shape[:2]
        sx, sy = w / im["width"], h / im["height"]
        maske = np.zeros((h, w), np.uint8)
        rle = 0
        for a in gruplar.get(im["id"], []):
            if not isinstance(a["segmentation"], list):
                rle += 1
                continue
            for poli in a["segmentation"]:
                p = np.array(poli, np.float32).reshape(-1, 2) * [sx, sy]
                cv2.fillPoly(maske, [p.round().astype(np.int32)], 255)
        kimlik = im["file_name"].split("_jpg")[0]
        cv2.imwrite(str(klasor / "masks" / (kimlik + ".png")), maske)
        oran = (maske > 0).mean()
        oranlar.append(oran)
        print("%s  %dx%d  poligon=%d  maske_orani=%.5f  rle=%d" % (
            kimlik, w, h, len(gruplar.get(im["id"], [])), oran, rle))
        kucuk = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_AREA)
        km = cv2.resize(maske, (512, 512), interpolation=cv2.INTER_AREA) > 0
        kucuk[km] = (255, 0, 0)
        kartlar.append((kimlik, kucuk))
    print("Goruntu: %d | ortalama maske orani: %.5f | min %.5f | max %.5f" % (
        len(oranlar), np.mean(oranlar), min(oranlar), max(oranlar)))
    sut = 4 if len(kartlar) <= 16 else 5
    sat = math.ceil(len(kartlar) / sut)
    fig, ax = plt.subplots(sat, sut, figsize=(4 * sut, 4 * sat))
    ax = np.atleast_2d(ax)
    for a_ in ax.ravel():
        a_.axis("off")
    for a_, (kimlik, kucuk) in zip(ax.ravel(), kartlar):
        a_.imshow(kucuk)
        a_.set_title(kimlik, fontsize=10)
    fig.tight_layout()
    fig.savefig(DOCS / kontrol, dpi=80)
    plt.close(fig)
    print("Yazildi:", kontrol)

def yeni_sizinti():
    """data/yeni_ucak_coco icindeki `yeni_` goruntuleri: test (40 gercek), hasarsiz taban ve dev ile dHash karsilastirmasi.
    Ayrica yeni goruntulerin kendi aralarindaki yakin ciftleri (ayni sahne adaylari) listeler."""
    klasor = ROOT / "data" / "yeni_ucak_coco" / "train"
    ad_kisa = lambda p: p.name.split("_jpg")[0]
    ref = []
    with open(TEST_MAN, newline="", encoding="utf-8-sig") as f:
        for m in csv.DictReader(f):
            if m["kaynak"] == "gercek":
                ref.append(("test:" + m["id"], TEST_IMG / m["dosya"]))
    if CLEAN.exists():
        ref += [("taban:" + p.name[:20], p) for p in sorted(CLEAN.glob("*.jpg"))]
    ref += [("dev:" + ad_kisa(p), p) for p in sorted(klasor.glob("dev_*.jpg"))]
    ref_h = [(ad, dhash(cv2.imread(str(yol)))) for ad, yol in ref if cv2.imread(str(yol)) is not None]
    yeni = [(ad_kisa(p), dhash(cv2.imread(str(p)))) for p in sorted(klasor.glob("yeni_*.jpg"))]
    print(f"{len(yeni)} yeni goruntu x {len(ref_h)} referans (test, taban, dev)")
    print(f"\nHer yeni goruntunun en yakin referansi (Hamming <= {ESIK_HAMMING}: ayni fotograf sayilir):")
    yakin = []
    yol_yeni = {ad_kisa(p): p for p in klasor.glob("yeni_*.jpg")}
    yol_ref = dict(ref)
    sorun = 0
    for ad, h in yeni:
        d, rad = min((int((h != rh).sum()), rad) for rad, rh in ref_h)
        isaret = "  <-- AYNI FOTOGRAF OLABILIR" if d <= ESIK_HAMMING else ""
        sorun += d <= ESIK_HAMMING
        if d <= 16:
            yakin.append((d, ad, rad))
        print(f"  {ad}: mesafe {d:2d}  ~ {rad}{isaret}")
    print(f"Esigin altinda: {sorun}")
    if yakin:
        yakin.sort()
        fig, ax = plt.subplots(len(yakin), 2, figsize=(7, 3.4 * len(yakin)))
        ax = np.atleast_2d(ax)
        for r, (d, ad, rad) in enumerate(yakin):
            for c, (yol, bas) in enumerate([(yol_yeni[ad], ad), (yol_ref[rad], rad)]):
                ax[r, c].imshow(cv2.cvtColor(cv2.imread(str(yol)), cv2.COLOR_BGR2RGB))
                ax[r, c].set_title(f"{bas} (d={d})", fontsize=8)
                ax[r, c].axis("off")
        fig.tight_layout()
        fig.savefig(DOCS / "yeni_sizinti.png", dpi=60)
        print("Yazildi: yeni_sizinti.png")
    print("\nYeni goruntuler arasi yakin ciftler (mesafe <= 20):")
    for i in range(len(yeni)):
        for j in range(i + 1, len(yeni)):
            d = int((yeni[i][1] != yeni[j][1]).sum())
            if d <= 20:
                print(f"  {yeni[i][0]} ~ {yeni[j][0]}: {d}")

if __name__ == "__main__":
    import sys
    if "--maske-yeni" in sys.argv:
        ucak_dev_maskeler(ROOT / "data" / "yeni_ucak_coco", "yeni_", "yeni_ucak_maske_kontrol.png")
    elif "--sizinti-yeni" in sys.argv:
        yeni_sizinti()
    elif "--maske" in sys.argv:
        ucak_dev_maskeler()
    elif "--kutular" in sys.argv:
        ucak_dev_kutular()
    else:
        main()