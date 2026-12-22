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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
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

def etiket_adayi_sec(n=60, min_kenar=800):
    """Yeni piksel etiketlemesi için çatlak içeren Roboflow fotoğraflarını seçer.
    Test ve mevcut ayar kümesiyle benzerlik grubunu paylaşanlar elenir (sızıntı önleme); her gruptan
    en yüksek çözünürlüklü tek fotoğraf alınır; kalanlar rastgele (tohum 0) örneklenir.
    Çıktı: data/etiket_adayi/yeni_###.jpg ve docs/etiket_adayi.csv"""
    adaylar = {}
    for ad, yol, kutular, ds in fotograflari_topla():
        if any(SINIFLAR.get(k[0]) == "crack" for k in kutular):
            adaylar[f"{ds}/{ad}"] = yol
    hashler, boyut = {}, {}
    for anahtar, yol in adaylar.items():
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if img is not None:
            hashler[anahtar] = dhash(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            boyut[anahtar] = max(img.shape[:2])
    referans = []
    for klasor in (ROOT / "data" / "test" / "images", ROOT / "data" / "dev_ucak_coco" / "train"):
        for yol in sorted(klasor.glob("*")):
            img = cv2.imread(str(yol), cv2.IMREAD_COLOR) if yol.suffix.lower() in (".jpg", ".jpeg", ".png") else None
            if img is not None:
                anahtar = f"referans/{klasor.parent.name}/{yol.stem}"
                hashler[anahtar] = dhash(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                referans.append(anahtar)
    grup = gruplari_bul(hashler)
    yasak = {grup[a] for a in referans}
    elenen = [a for a in hashler if a in adaylar and grup[a] in yasak]
    uygun = {}
    for a in hashler:
        if a in adaylar and grup[a] not in yasak:
            uygun.setdefault(grup[a], []).append(a)
    secilen = [max(v, key=lambda a: boyut[a]) for v in uygun.values()]
    yuksek = sorted(a for a in secilen if boyut[a] >= min_kenar)
    print(f"Çatlaklı Roboflow fotoğrafı: {len(adaylar)} | test/ayar kümesiyle aynı grupta (elendi): {len(elenen)}"
          f" | benzersiz uygun grup: {len(secilen)} | çözünürlüğü >= {min_kenar} px: {len(yuksek)}")
    random.seed(0)
    random.shuffle(yuksek)
    yuksek = yuksek[:n]
    hedef = ROOT / "data" / "etiket_adayi"
    hedef.mkdir(parents=True, exist_ok=True)
    satirlar = []
    for i, a in enumerate(yuksek, 1):
        img = cv2.imread(str(adaylar[a]), cv2.IMREAD_COLOR)
        kimlik = f"yeni_{i:03d}"
        cv2.imwrite(str(hedef / f"{kimlik}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        satirlar.append({"id": kimlik, "kaynak": a, "genislik": img.shape[1], "yukseklik": img.shape[0]})
    with open(DOCS / "etiket_adayi.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "kaynak", "genislik", "yukseklik"])
        w.writeheader()
        w.writerows(satirlar)
    print(f"Yazıldı: {hedef} ({len(satirlar)} görüntü), docs/etiket_adayi.csv")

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
    X_d, X_r, y, g = el_ozellikleri()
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

def el_ozellikleri():
    """Manifest sırasıyla: gri doku (46), renk (6), sınıf, grup."""
    with open(H3 / "kirpinti_manifest.csv", newline="", encoding="utf-8-sig") as f:
        satirlar = list(csv.DictReader(f))
    X_d, X_r = [], []
    for s in satirlar:
        bgr = cv2.imread(str(H3 / "kirpinti" / s["dosya"]), cv2.IMREAD_COLOR)
        X_d.append(doku_ozellik(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
        X_r.append(renk_ozellik(bgr))
    y = np.array([s["sinif"] for s in satirlar])
    g = np.array([int(s["grup"]) for s in satirlar])
    return np.array(X_d), np.array(X_r), y, g


def cnn_ozellikleri(ag="resnet50"):
    """ImageNet ağırlıklı hazır ağ, ince ayar yok. Önbellek: ozellik_cnn_<ag>.npy
    ag: resnet50 (2048), densenet201 (1920), vgg16 (fc7, 4096), alexnet (fc7, 4096)."""
    import torch
    import torchvision
    M = torchvision.models
    with open(H3 / "kirpinti_manifest.csv", newline="", encoding="utf-8-sig") as f:
        satirlar = list(csv.DictReader(f))
    onbellek = H3 / f"ozellik_cnn_{ag}.npy"
    if onbellek.exists():
        X = np.load(onbellek)
        if len(X) == len(satirlar):
            return X
    if ag == "resnet50":
        model = M.resnet50(weights=M.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity()
    elif ag == "densenet201":
        model = M.densenet201(weights=M.DenseNet201_Weights.IMAGENET1K_V1)
        model.classifier = torch.nn.Identity()
    elif ag == "vgg16":
        model = M.vgg16(weights=M.VGG16_Weights.IMAGENET1K_V1)
        model.classifier = model.classifier[:5]
    elif ag == "alexnet":
        model = M.alexnet(weights=M.AlexNet_Weights.IMAGENET1K_V1)
        model.classifier = model.classifier[:6]
    else:
        raise ValueError(ag)
    model.eval()
    ort = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    cikti = []
    with torch.no_grad():
        for i in range(0, len(satirlar), 32):
            grup = []
            for s in satirlar[i:i + 32]:
                bgr = cv2.imread(str(H3 / "kirpinti" / s["dosya"]), cv2.IMREAD_COLOR)
                grup.append(cv2.cvtColor(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_CUBIC),
                                         cv2.COLOR_BGR2RGB))
            x = torch.from_numpy(np.stack(grup)).permute(0, 3, 1, 2).float() / 255.0
            cikti.append(model((x - ort) / std).numpy())
            print(f"  {ag} özellikleri: {min(i + 32, len(satirlar))}/{len(satirlar)}", end="\r")
    X = np.concatenate(cikti)
    np.save(onbellek, X)
    print()
    return X

def grup_bootstrap_ci(y, tah, g, n=1000, seed=0, hedef=0.85):
    """Aynı fotoğraf grubundaki kırpıntılar birlikte örneklenir (grup bazlı bootstrap).
    Döndürür: (doğruluk %95 GA), (makro F1 %95 GA), doğruluğun >= hedef olduğu örnekleme oranı."""
    rng = np.random.default_rng(seed)
    gruplar = np.unique(g)
    idx = {k: np.nonzero(g == k)[0] for k in gruplar}
    acc, mf1 = [], []
    for _ in range(n):
        sec = np.concatenate([idx[k] for k in rng.choice(gruplar, len(gruplar))])
        acc.append(accuracy_score(y[sec], tah[sec]))
        mf1.append(f1_score(y[sec], tah[sec], labels=SINIF_SIRA, average="macro"))
    return (np.percentile(acc, [2.5, 97.5]), np.percentile(mf1, [2.5, 97.5]),
            float(np.mean(np.array(acc) >= hedef)))

def eslestirilmis_bootstrap(y, tah_a, tah_b, g, n=1000, seed=0):
    """İki modelin doğruluk farkı (a - b) için grup bazlı eşleştirilmiş bootstrap.
    Her örneklemede aynı fotoğraf grupları iki modele birden uygulanır.
    Döndürür: fark, (%95 GA alt, üst), farkın > 0 olduğu örnekleme oranı."""
    rng = np.random.default_rng(seed)
    gruplar = np.unique(g)
    idx = {k: np.nonzero(g == k)[0] for k in gruplar}
    dogru_a, dogru_b = (tah_a == y), (tah_b == y)
    fark = []
    for _ in range(n):
        sec = np.concatenate([idx[k] for k in rng.choice(gruplar, len(gruplar))])
        fark.append(dogru_a[sec].mean() - dogru_b[sec].mean())
    fark = np.array(fark)
    return float(dogru_a.mean() - dogru_b.mean()), np.percentile(fark, [2.5, 97.5]), float(np.mean(fark > 0))

def cnn_karsilastir():
    X_d, X_r, y, g = el_ozellikleri()
    X_c = cnn_ozellikleri()
    katlar = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(X_d, y, g))
    ic = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)

    def svm_ic():
        return GridSearchCV(make_pipeline(StandardScaler(), SVC(gamma="scale", class_weight="balanced")),
                            {"svc__C": [1, 10, 100]}, cv=ic, scoring="f1_macro", n_jobs=-1)

    def lojistik_ic():
        return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
                            {"logisticregression__C": [0.001, 0.01, 0.1, 1]}, cv=ic, scoring="f1_macro", n_jobs=-1)

    def dogrusal_svm_ic():
        return GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="linear", class_weight="balanced")),
                            {"svc__C": [0.001, 0.01, 0.1, 1]}, cv=ic, scoring="f1_macro", n_jobs=-1)

    deneyler = [("gri doku (el yapımı)", X_d, svm_ic),
                ("doku+renk (el yapımı)", np.hstack([X_d, X_r]), svm_ic),
                ("CNN (ResNet50)", X_c, lojistik_ic),
                ("CNN + doku+renk", np.hstack([X_c, X_d, X_r]), lojistik_ic),
                ("AlexNet+LR", cnn_ozellikleri("alexnet"), lojistik_ic),
                ("VGG16+dogrusal SVM", cnn_ozellikleri("vgg16"), dogrusal_svm_ic),
                ("DenseNet201+LR", cnn_ozellikleri("densenet201"), lojistik_ic)]
        
    print(f"\n{'deney':<24}{'doğruluk':>9}{'makro F1':>10}{'± kat':>7}" + "".join(f"{s:>11}" for s in SINIF_SIRA))
    sonuc, en_f1, en_tah, en_ad = [], -1, None, ""
    tahminler = {}
    for ad, X, uret in deneyler:
        tah = np.empty(len(y), dtype=object)
        kat_f1, secilen = [], []
        for tr, te in katlar:
            m = uret().fit(X[tr], y[tr], groups=g[tr])
            tah[te] = m.predict(X[te])
            secilen.append(list(m.best_params_.values())[0])
            kat_f1.append(f1_score(y[te], tah[te].astype(str), labels=SINIF_SIRA, average="macro"))
        tah = tah.astype(str)
        tahminler[ad] = tah
        sinif_f1 = f1_score(y, tah, labels=SINIF_SIRA, average=None)
        dogruluk, makro = accuracy_score(y, tah), f1_score(y, tah, labels=SINIF_SIRA, average="macro")
        print(f"{ad:<24}{dogruluk:>9.3f}{makro:>10.3f}{np.std(kat_f1):>7.3f}"
              + "".join(f"{v:>11.3f}" for v in sinif_f1) + f"   (seçilen C: {secilen})")
        (a_alt, a_ust), (f_alt, f_ust), p85 = grup_bootstrap_ci(y, tah, g)
        print(f"{'':<24}%95 GA: doğruluk {a_alt:.3f}-{a_ust:.3f} | makro F1 {f_alt:.3f}-{f_ust:.3f}"
              f" | doğruluk >= 0.85 olan örnekleme oranı %{100 * p85:.0f}")
        sonuc.append({"deney": ad, "dogruluk": round(dogruluk, 4), "makro_f1": round(makro, 4),
                      "makro_f1_kat_std": round(float(np.std(kat_f1)), 4),
                      "dogruluk_ga_alt": round(float(a_alt), 4), "dogruluk_ga_ust": round(float(a_ust), 4),
                      "makro_f1_ga_alt": round(float(f_alt), 4), "makro_f1_ga_ust": round(float(f_ust), 4),
                      **{f"f1_{s}": round(float(v), 4) for s, v in zip(SINIF_SIRA, sinif_f1)}})
        if makro > en_f1:
            en_f1, en_tah, en_ad = makro, tah, ad
    out = ROOT / "results" / "h3_sonuc_cnn.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sonuc[0].keys()))
        w.writeheader()
        w.writerows(sonuc)
    print("\nEşleştirilmiş grup bootstrap (doğruluk farkı, %95 GA):")
    for a_ad, b_ad in (("DenseNet201+LR", "CNN (ResNet50)"), ("AlexNet+LR", "CNN (ResNet50)"),
                       ("DenseNet201+LR", "AlexNet+LR")):
        fark, (alt, ust), p = eslestirilmis_bootstrap(y, tahminler[a_ad], tahminler[b_ad], g)
        print(f"  {a_ad} - {b_ad}: {fark:+.3f}  GA [{alt:+.3f}, {ust:+.3f}]  fark>0 oranı %{100 * p:.0f}")
    print(f"\nEn iyi (makro F1): {en_ad}\nKarışıklık matrisi (satır: gerçek, sütun: tahmin) {SINIF_SIRA}:")
    print(confusion_matrix(y, en_tah, labels=SINIF_SIRA))
    print("Yazıldı:", out)

H3_MODEL = ROOT / "models" / "h3_resnet50_lojistik.joblib"
_cnn_onbellek = {}


def son_model_kaydet():
    """H3 son modeli: ResNet50 özellikleri + lojistik regresyon (cnn_karsilastir ile aynı iç CV ızgarası),
    TÜM kırpıntılarla eğitilip kaydedilir. Başarı ölçümü yine cnn_karsilastir'daki gruplu CV sayılarıdır."""
    import joblib
    _, _, y, g = el_ozellikleri()
    X = cnn_ozellikleri()
    ic = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    m = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
                     {"logisticregression__C": [0.001, 0.01, 0.1, 1]}, cv=ic, scoring="f1_macro", n_jobs=-1)
    m.fit(X, y, groups=g)
    H3_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(m.best_estimator_, H3_MODEL)
    print("seçilen C:", m.best_params_, "| sınıflar:", list(m.best_estimator_.classes_), "| Yazıldı:", H3_MODEL)


def kirpinti_tahmin(bgr_listesi):
    """128x128 BGR kırpıntı listesi -> (sınıf adları, olasılıklar). cnn_ozellikleri ile aynı ön işleme."""
    import joblib
    import torch
    import torchvision
    if not _cnn_onbellek:
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Identity()
        m.eval()
        _cnn_onbellek["cnn"], _cnn_onbellek["lr"] = m, joblib.load(H3_MODEL)
    ort = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = np.stack([cv2.cvtColor(cv2.resize(b, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
                  for b in bgr_listesi])
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        f = _cnn_onbellek["cnn"]((x - ort) / std).numpy()
    lr = _cnn_onbellek["lr"]
    return lr.classes_, lr.predict_proba(f)

YOLO_KLASOR = ROOT / "data" / "yolo_hasar"
YOLO_SINIFLAR = ["crack", "corrosion", "paint-off"]


def yolo_hazirla(k=5):
    """Kutu düzeyinde tespit (YOLO) verisi: tüm fotoğraflar tek klasörde (images/, labels/) + folds.csv.
    Bölme H3'ün fotoğraf grupları üzerinden StratifiedGroupKFold (benzer fotoğraflar iki tarafa düşmez).
    Yalnızca kırpıntı manifestinde grubu olan fotoğraflar alınır."""
    import shutil
    from sklearn.model_selection import StratifiedGroupKFold
    with open(H3 / "kirpinti_manifest.csv", newline="", encoding="utf-8-sig") as f:
        grup_of = {s["foto"]: int(s["grup"]) for s in csv.DictReader(f)}
    (YOLO_KLASOR / "images").mkdir(parents=True, exist_ok=True)
    (YOLO_KLASOR / "labels").mkdir(parents=True, exist_ok=True)
    satirlar = []
    for ad, yol, kutular, ds in fotograflari_topla():
        anahtar = f"{ds}/{ad}"
        if anahtar not in grup_of:
            continue
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        etiketler = []
        for kat, x, y, bw, bh in kutular:
            s = SINIFLAR.get(kat)
            if s is None:
                continue
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            etiketler.append((YOLO_SINIFLAR.index(s), (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
        if not etiketler:
            continue
        dosya = f"f{len(satirlar):04d}.jpg"
        ol = 640 / max(h, w)          # YOLO eğitimi zaten 640'a küçültür; yükleme boyutu düşsün
        kucuk = img if ol >= 1 else cv2.resize(img, (round(w * ol), round(h * ol)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(YOLO_KLASOR / "images" / dosya), kucuk, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (YOLO_KLASOR / "labels" / (Path(dosya).stem + ".txt")).write_text(
            "".join(f"{c} {a:.6f} {b:.6f} {d:.6f} {e:.6f}\n" for c, a, b, d, e in etiketler), encoding="utf-8")
        sayim = Counter(e[0] for e in etiketler)
        satirlar.append({"dosya": dosya, "foto": anahtar, "grup": grup_of[anahtar],
                         "baskin": sayim.most_common(1)[0][0],
                         **{f"n_{s}": sayim.get(i, 0) for i, s in enumerate(YOLO_SINIFLAR)}})
    print(f"\nTespit verisi: {len(satirlar)} fotoğraf, {len(set(s['grup'] for s in satirlar))} grup")
    kat = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
    for fold, (_, te) in enumerate(kat.split(np.zeros(len(satirlar)), [s["baskin"] for s in satirlar],
                                             [s["grup"] for s in satirlar])):
        for i in te:
            satirlar[i]["fold"] = fold
    with open(YOLO_KLASOR / "folds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)
    print(f"{'kat':>4}{'foto':>6}" + "".join(f"{s:>12}" for s in YOLO_SINIFLAR) + "   (kutu sayıları)")
    for fold in range(k):
        grup = [s for s in satirlar if s["fold"] == fold]
        print(f"{fold:>4}{len(grup):>6}" + "".join(f"{sum(s['n_' + c] for s in grup):>12}" for c in YOLO_SINIFLAR))
    print("Yazıldı:", YOLO_KLASOR)

if __name__ == "__main__":
    if "--kirpinti" in sys.argv:
        kirpinti_cikar()
    elif "--siniflandir" in sys.argv:
        siniflandir()
    elif "--cnn" in sys.argv:
        cnn_karsilastir()
    elif "--etiket-adayi" in sys.argv:
        etiket_adayi_sec()
    elif "--son-model" in sys.argv:
        son_model_kaydet() 
    elif "--yolo-hazirla" in sys.argv:
        yolo_hazirla()
    else:
        print(__doc__)