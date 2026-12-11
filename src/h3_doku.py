"""H3: doku sınıflandırması (çatlak / korozyon / boya hasarı / hasarsız).

Çalıştır:  python src/h3_doku.py --kirpinti
  Roboflow kutu etiketlerinden kırpıntılar + hasarsız yamalar çıkarır, benzer fotoğrafları gruplar.
Çıktı: data/h3/kirpinti/<sinif>/*.png, data/h3/kirpinti_manifest.csv, docs/h3_kirpinti_<sinif>.png
Not: kutular fotoğraf bazında kullanılır; çapraz doğrulama 'grup' sütununa göre yapılacak (sızıntı önleme).
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
RF = ROOT / "data" / "raw" / "aircraft_roboflow"
TEMIZ = ROOT / "data" / "raw" / "aircraft_clean"
H3 = ROOT / "data" / "h3"
DOCS = ROOT / "docs"
BOYUT = 128          # tüm kırpıntılar 128x128'e getirilir
MIN_KENAR = 32       # bundan küçük kutular atlanır
SAGLAM_N = 450       # Roboflow fotoğraflarından alınacak hasarsız yama sayısı
SINIFLAR = {"crack": "crack", "cracks": "crack", "corrosion": "corrosion",
            "paint-off": "paint-off", "paint_off": "paint-off", "paintoff": "paint-off"}


def foto_adi(dosya):
    return dosya.split(".rf.")[0]       # Roboflow artırılmış kopyaları aynı fotoğraftır


def dhash(gri):
    k = cv2.resize(gri, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits((k[:, 1:] > k[:, :-1]).ravel()).tobytes(), "big")


def gruplari_bul(hashler):
    """Hamming uzaklığı <= 10 olan fotoğrafları aynı gruba koyar (union-find)."""
    adlar = list(hashler)
    ust = {a: a for a in adlar}

    def bul(a):
        while ust[a] != a:
            ust[a] = ust[ust[a]]
            a = ust[a]
        return a

    h = np.array([hashler[a] for a in adlar], dtype=np.uint64)
    for i in range(len(adlar) - 1):
        x = h[i] ^ h[i + 1:]
        say = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for j in np.nonzero(say <= 10)[0]:
            ust[bul(adlar[i + 1 + j])] = bul(adlar[i])
    return {a: bul(a) for a in adlar}


def cakisiyor(a, b, marj=15):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw < bx - marj or bx + bw < ax - marj or ay + ah < by - marj or by + bh < ay - marj)


def kirp(img, x, y, w, h):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(x + w)), min(H, int(y + h))
    if x1 - x0 < MIN_KENAR or y1 - y0 < MIN_KENAR:
        return None
    return cv2.resize(img[y0:y1, x0:x1], (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)


def fotograflari_topla():
    """[(foto_adi, yol, kutular[(kategori, x, y, w, h)], veri_kumesi)]; artırılmış kopyalar tek sayılır."""
    gorulen, foto, ham = set(), [], Counter()
    for ds in sorted(p for p in RF.iterdir() if p.is_dir()):
        for sp in ("train", "valid", "test"):
            js = ds / sp / "_annotations.coco.json"
            if not js.exists():
                continue
            d = json.loads(js.read_text(encoding="utf-8"))
            kat = {c["id"]: c["name"].strip().lower() for c in d["categories"]}
            ann = {}
            for a in d["annotations"]:
                ann.setdefault(a["image_id"], []).append(a)
            for im in d["images"]:
                ad = foto_adi(im["file_name"])
                if (ds.name, ad) in gorulen:
                    continue
                gorulen.add((ds.name, ad))
                kutular = []
                for a in ann.get(im["id"], []):
                    ham[(ds.name, kat[a["category_id"]])] += 1
                    kutular.append((kat[a["category_id"]],) + tuple(a["bbox"]))
                foto.append((ad, ds / sp / im["file_name"], kutular, ds.name))
    print("Kategoriler (veri kümesi, ad): kutu sayısı")
    for k, v in sorted(ham.items()):
        print("  ", k, v, "" if k[1] in SINIFLAR else "  <- kullanılmıyor")
    return foto


def kirpinti_cikar():
    random.seed(0)
    fotolar = fotograflari_topla()
    for s in ("crack", "corrosion", "paint-off", "healthy"):
        (H3 / "kirpinti" / s).mkdir(parents=True, exist_ok=True)
    satirlar, kenarlar, hashler, sayac = [], [], {}, Counter()

    def kaydet(sinif, foto, ds, kirpinti, w, h):
        sayac[sinif] += 1
        kimlik = f"{sinif}_{sayac[sinif]:04d}"
        cv2.imwrite(str(H3 / "kirpinti" / sinif / (kimlik + ".png")), kirpinti)
        satirlar.append({"id": kimlik, "sinif": sinif, "foto": foto, "veri_kumesi": ds,
                         "dosya": f"{sinif}/{kimlik}.png", "kutu_w": int(w), "kutu_h": int(h)})

    for ad, yol, kutular, ds in fotolar:
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if img is None:
            continue
        foto = f"{ds}/{ad}"
        hashler[foto] = dhash(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        for kat, x, y, w, h in kutular:
            sinif = SINIFLAR.get(kat)
            k = kirp(img, x, y, w, h) if sinif else None
            if k is not None:
                kenarlar.append(int(max(MIN_KENAR, (w * h) ** 0.5)))
                kaydet(sinif, foto, ds, k, w, h)

    temiz = {}
    for yol in sorted(TEMIZ.glob("*")):
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR) if yol.suffix.lower() in (".jpg", ".jpeg", ".png") else None
        if img is not None:
            temiz[f"temiz/{yol.stem}"] = yol
            hashler[f"temiz/{yol.stem}"] = dhash(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    def bitki_mi(yama):
        hsv = cv2.cvtColor(yama, cv2.COLOR_BGR2HSV)
        yesil = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 50)
        return yesil.mean() > 0.4

    def saglam_yama(img, kutular):
        H, W = img.shape[:2]
        for _ in range(20):
            k = min(random.choice(kenarlar), H // 2, W // 2)
            if k < MIN_KENAR:
                continue
            x, y = random.randint(0, W - k), random.randint(0, H - k)
            if not any(cakisiyor((x, y, k, k), b[1:], 15) for b in kutular):
                yama = kirp(img, x, y, k, k)
                if yama is not None and not bitki_mi(yama):
                    return yama, k
        return None, 0

    adaylar = list(fotolar)
    random.shuffle(adaylar)
    n_saglam = 0
    for ad, yol, kutular, ds in adaylar:
        if n_saglam >= SAGLAM_N:
            break
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        yama, k = saglam_yama(img, kutular) if img is not None else (None, 0)
        if yama is not None:
            kaydet("healthy", f"{ds}/{ad}", ds, yama, k, k)
            n_saglam += 1
    for foto, yol in temiz.items():
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        for _ in range(6):
            yama, k = saglam_yama(img, [])
            if yama is not None:
                kaydet("healthy", foto, "temiz", yama, k, k)

    grup = gruplari_bul(hashler)
    kodlar = {g: i for i, g in enumerate(sorted(set(grup.values())))}
    for s in satirlar:
        s["grup"] = kodlar[grup[s["foto"]]]
    with open(H3 / "kirpinti_manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "sinif", "foto", "grup", "veri_kumesi", "dosya", "kutu_w", "kutu_h"])
        w.writeheader()
        w.writerows(satirlar)

    kume = {}
    for foto_, g in grup.items():
        kume.setdefault(g, []).append(foto_)
    coklu = [v for v in kume.values() if len(v) > 1]
    capraz = [v for v in coklu if len({x.split("/")[0] for x in v}) > 1]
    print(f"\nKırpıntı sayıları: {dict(sayac)}")
    print(f"Fotoğraf: {len(grup)} | benzerlik grubu: {len(kume)} | birden çok fotoğraflı grup: {len(coklu)}"
          f" (veri kümeleri arası: {len(capraz)})")
    for sinif in sayac:
        print(f"  {sinif:10s}: {len({s['grup'] for s in satirlar if s['sinif'] == sinif})} farklı grup")
    kontrol_sayfalari(satirlar)


def kontrol_sayfalari(satirlar):
    for sinif in sorted({s["sinif"] for s in satirlar}):
        sec = [s for s in satirlar if s["sinif"] == sinif]
        random.shuffle(sec)
        fig, ax = plt.subplots(6, 8, figsize=(12, 9))
        for a_ in ax.ravel():
            a_.axis("off")
        for a_, s in zip(ax.ravel(), sec[:48]):
            a_.imshow(cv2.cvtColor(cv2.imread(str(H3 / "kirpinti" / s["dosya"])), cv2.COLOR_BGR2RGB))
        fig.suptitle(f"{sinif}  (n={len(sec)})")
        fig.tight_layout()
        fig.savefig(DOCS / f"h3_kirpinti_{sinif}.png", dpi=70)
        plt.close(fig)
        print("Yazıldı: h3_kirpinti_%s.png" % sinif)

GLCM_OZELLIK = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
SINIF_SIRA = ["crack", "corrosion", "paint-off", "healthy"]


def doku_ozellik(gri):
    """GLCM (3 mesafe x 4 yön ortalaması, 6 özellik = 18) + LBP uniform (P8R1: 10, P16R2: 18) = 46 özellik."""
    q = (gri // 8).astype(np.uint8)                       # 256 -> 32 gri düzeyi
    g = graycomatrix(q, [1, 2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=32, symmetric=True, normed=True)
    f = np.concatenate([graycoprops(g, p).mean(axis=1) for p in GLCM_OZELLIK])
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(gri, P, R, method="uniform").astype(int)
        f = np.concatenate([f, np.bincount(lbp.ravel(), minlength=P + 2) / lbp.size])
    return f


def renk_ozellik(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    return np.concatenate([hsv.mean(0), hsv.std(0)])


def siniflandir():
    with open(H3 / "kirpinti_manifest.csv", newline="", encoding="utf-8-sig") as f:
        satirlar = list(csv.DictReader(f))
    X_d, X_r = [], []
    for s in satirlar:
        bgr = cv2.imread(str(H3 / "kirpinti" / s["dosya"]), cv2.IMREAD_COLOR)
        X_d.append(doku_ozellik(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
        X_r.append(renk_ozellik(bgr))
    X_d, X_r = np.array(X_d), np.array(X_r)
    y = np.array([s["sinif"] for s in satirlar])
    g = np.array([int(s["grup"]) for s in satirlar])
    print(f"Kırpıntı: {len(y)} | grup: {len(set(g))} | özellik: doku {X_d.shape[1]}, renk {X_r.shape[1]}"
          f" | çoğunluk sınıfı doğruluğu: {max(Counter(y).values()) / len(y):.3f}")

    kumeler = {"doku (gri GLCM+LBP)": X_d, "doku+renk": np.hstack([X_d, X_r])}
    modeller = {
        "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced")),
        "RF": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                             random_state=0, n_jobs=-1),
    }
    katlar = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(X_d, y, g))

    print(f"\n{'özellikler':<21}{'model':<5}{'doğruluk':>9}{'makro F1':>10}{'± kat':>7}"
          + "".join(f"{s:>11}" for s in SINIF_SIRA))
    sonuc, en_f1, en_tah, en_ad = [], -1, None, ""
    for k_ad, X in kumeler.items():
        for m_ad, uret in modeller.items():
            tah = np.empty(len(y), dtype=object)
            kat_f1 = []
            for tr, te in katlar:
                tah[te] = uret().fit(X[tr], y[tr]).predict(X[te])
                kat_f1.append(f1_score(y[te], tah[te].astype(str), labels=SINIF_SIRA, average="macro"))
            tah = tah.astype(str)
            sinif_f1 = f1_score(y, tah, labels=SINIF_SIRA, average=None)
            dogruluk, makro = accuracy_score(y, tah), f1_score(y, tah, labels=SINIF_SIRA, average="macro")
            print(f"{k_ad:<21}{m_ad:<5}{dogruluk:>9.3f}{makro:>10.3f}{np.std(kat_f1):>7.3f}"
                  + "".join(f"{v:>11.3f}" for v in sinif_f1))
            sonuc.append({"ozellikler": k_ad, "model": m_ad, "dogruluk": round(dogruluk, 4),
                          "makro_f1": round(makro, 4), "makro_f1_kat_std": round(float(np.std(kat_f1)), 4),
                          **{f"f1_{s}": round(float(v), 4) for s, v in zip(SINIF_SIRA, sinif_f1)}})
            if makro > en_f1:
                en_f1, en_tah, en_ad = makro, tah, f"{k_ad} + {m_ad}"

    out = ROOT / "results" / "h3_sonuc.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sonuc[0].keys()))
        w.writeheader()
        w.writerows(sonuc)

    cm = confusion_matrix(y, en_tah, labels=SINIF_SIRA)
    print(f"\nEn iyi (makro F1): {en_ad}\nKarışıklık matrisi (satır: gerçek, sütun: tahmin) {SINIF_SIRA}:\n{cm}")
    oran = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n%{100 * oran[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if oran[i, j] > 0.5 else "black")
    ax.set_xticks(range(4)); ax.set_xticklabels(SINIF_SIRA, fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(SINIF_SIRA, fontsize=8)
    ax.set_xlabel("tahmin"); ax.set_ylabel("gerçek"); ax.set_title(en_ad, fontsize=9)
    fig.tight_layout()
    fig.savefig(DOCS / "h3_karisiklik.png", dpi=100)
    print("Yazıldı:", out)
    print("Yazıldı: docs/h3_karisiklik.png")

if __name__ == "__main__":
    if "--kirpinti" in sys.argv:
        kirpinti_cikar()
    elif "--siniflandir" in sys.argv:
        siniflandir()
    else:
        print(__doc__)