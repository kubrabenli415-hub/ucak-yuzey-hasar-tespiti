"""Crack500 üzerinde eğitilmiş U-Net (ResNet34) ile çatlak maskesi tahmini.

Ağırlıklar: models/unet_crack500_best.pt (Kaggle'da eğitildi, git'te yok).
Girdi renkli (BGR) görüntü; ön işleme yok, yalnızca ImageNet normalizasyonu.
"""
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parents[1]
AGIRLIK = ROOT / "models" / "unet_crack500_best.pt"
ORT = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ESIK = 0.5   # eğitimde seçilen sabit değer; test üzerinde ayarlanmaz

_cihaz = "cuda" if torch.cuda.is_available() else "cpu"
_modeller = {}


def yukle(agirlik=AGIRLIK):
    agirlik = Path(agirlik)
    if agirlik not in _modeller:
        m = smp.Unet("resnet34", encoder_weights=None, classes=1)
        m.load_state_dict(torch.load(agirlik, map_location="cpu"))
        _modeller[agirlik] = m.to(_cihaz).eval()
    return _modeller[agirlik]


@torch.no_grad()
def _olasilik_model(model, bgr, buyut=1.0):
    """Verilen model ile çatlak olasılığı (float32, görüntüyle aynı boyut).
    buyut != 1: görüntü büyütülerek tahmin edilir, olasılık haritası özgün boyuta (alan ortalamasıyla) indirilir."""
    h, w = bgr.shape[:2]
    if buyut != 1.0:
        bgr = cv2.resize(bgr, (round(w * buyut), round(h * buyut)), interpolation=cv2.INTER_CUBIC)
    gh, gw = bgr.shape[:2]
    x = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - ORT) / STD
    ph, pw = (-gh) % 32, (-gw) % 32          # U-Net 32'nin katı boyut ister
    if ph or pw:
        x = cv2.copyMakeBorder(x, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(_cihaz)
    p = torch.sigmoid(model(t))[0, 0].cpu().numpy()[:gh, :gw]
    if buyut != 1.0:
        p = cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)
    return p


def olasilik(bgr, agirlik=AGIRLIK, buyut=1.0):
    """Her piksel için çatlak olasılığı (float32, görüntüyle aynı boyut)."""
    return _olasilik_model(yukle(agirlik), bgr, buyut)


def tahmin(bgr, esik=ESIK, agirlik=AGIRLIK, buyut=1.0):
    """0/255 uint8 çatlak maskesi."""
    return ((olasilik(bgr, agirlik, buyut) >= esik) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Uçak ince ayarı (fine-tune): Crack500 ağırlıklarından başlar, uçak ayar kümesinde eğitir.
# Tarif ÖNCEDEN SABİT: ayar yapılmaz, "en iyi epoch" seçilmez (son epoch kaydedilir), test'e bakılmaz.
# Çalıştır:  python src/unet_crack.py --ince-ayar          (14 görüntü, mevcut model)
#            python src/unet_crack.py --cv [--k 8 --buyut 1.0 --epoch 40 --veri ... --cikti ... --agirlik ...]
# ---------------------------------------------------------------------------
FT_VERI = ROOT / "data" / "ucak_ft"
FT_AGIRLIK = ROOT / "models" / "unet_ucak_ft.pt"
FT34 = ROOT / "data" / "ucak_ft34"      # 14 + 20 görüntü + gruplar.csv (ucak_olcum.py --ft-hazirla-34)
FT34_AGIRLIK = ROOT / "models" / "unet_ucak_ft34.pt"   # 34 görüntüyle eğitilen son model
FT34_BUYUT = 1.5                                       # CV'de seçilen ölçek (tahminde de uygulanır)


def _ornek(img, m, crop, rng):
    """Rastgele ölçek + kırpma (yarısı çatlak çevresinden) + çevirme/döndürme + parlaklık."""
    s = rng.uniform(0.75, 1.5)
    h, w = m.shape
    yeni = (int(w * s), int(h * s))
    img = cv2.resize(img, yeni, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    m = cv2.resize(m, yeni, interpolation=cv2.INTER_NEAREST)
    h, w = m.shape
    ys, xs = np.nonzero(m)
    if len(ys) and rng.random() < 0.5:
        k = int(rng.integers(len(ys)))
        y0 = int(np.clip(ys[k] - rng.integers(crop), 0, h - crop))
        x0 = int(np.clip(xs[k] - rng.integers(crop), 0, w - crop))
    else:
        y0 = int(rng.integers(0, h - crop + 1))
        x0 = int(rng.integers(0, w - crop + 1))
    img, m = img[y0:y0 + crop, x0:x0 + crop], m[y0:y0 + crop, x0:x0 + crop]
    if rng.random() < 0.5:
        img, m = img[:, ::-1], m[:, ::-1]
    if rng.random() < 0.5:
        img, m = img[::-1], m[::-1]
    k = int(rng.integers(4))
    img, m = np.rot90(img, k), np.rot90(m, k)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255)
    x = (cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB) / 255.0 - ORT) / STD
    return (np.ascontiguousarray(x.transpose(2, 0, 1)).astype(np.float32),
            np.ascontiguousarray(m).astype(np.float32)[None])


def _egit(veri, epoch=40, crop=320, per_img=4, batch=8, lr=1e-4, seed=0, agirlik0=AGIRLIK, buyut=1.0):
    """Crack500 ağırlıklarından başlayıp veri [(bgr, maske 0/1)] üzerinde eğitir; SON epoch'taki modeli (eval) döndürür.
    epoch=0: eğitim yok (sıfır-atış taban çizgisi)."""
    import time
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if buyut != 1.0:
        veri = [(cv2.resize(i, (round(i.shape[1] * buyut), round(i.shape[0] * buyut)), interpolation=cv2.INTER_CUBIC),
                 cv2.resize(m, (round(m.shape[1] * buyut), round(m.shape[0] * buyut)), interpolation=cv2.INTER_NEAREST))
                for i, m in veri]
    model = smp.Unet("resnet34", encoder_weights=None, classes=1)
    model.load_state_dict(torch.load(agirlik0, map_location="cpu"))
    model = model.to(_cihaz)
    if epoch == 0:
        return model.eval()
    model.train()
    adim_ep = (len(veri) * per_img) // batch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoch * adim_ep)
    bce = torch.nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss("binary", from_logits=True)
    t0 = time.time()
    for ep in range(1, epoch + 1):
        sira = [i for i in range(len(veri)) for _ in range(per_img)]
        rng.shuffle(sira)
        toplam = 0.0
        for b in range(adim_ep):
            xs, ys = zip(*[_ornek(*veri[i], crop, rng) for i in sira[b * batch:(b + 1) * batch]])
            x = torch.from_numpy(np.stack(xs)).to(_cihaz)
            y = torch.from_numpy(np.stack(ys)).to(_cihaz)
            cikis = model(x)
            kayip = bce(cikis, y) + dice(cikis, y)
            opt.zero_grad()
            kayip.backward()
            opt.step()
            sch.step()
            toplam += kayip.item()
        print(f"  epoch {ep:2d}/{epoch}  kayıp {toplam / adim_ep:.4f}  ({time.time() - t0:.0f} sn)", flush=True)
    return model.eval()


def _veri_oku(klasor, adlar=None):
    klasor = Path(klasor)
    adlar = adlar or sorted(p.stem for p in (klasor / "images").glob("*.png"))
    return adlar, [(cv2.imread(str(klasor / "images" / f"{a}.png"), cv2.IMREAD_COLOR),
                    (cv2.imread(str(klasor / "masks" / f"{a}.png"), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8))
                   for a in adlar]


def ince_ayar(epoch=40, crop=320, per_img=4, batch=8, lr=1e-4, seed=0,
              veri=None, cikti=None, agirlik0=AGIRLIK, buyut=1.0):
    """veri=None: 14 görüntülük mevcut model (değişmez).
    veri=<klasör>: gruplar.csv'deki TÜM görüntülerle son model (--ince-ayar --veri ...)."""
    if veri is None:
        adlar, d = _veri_oku(FT_VERI)
    else:
        import csv
        veri = Path(veri)
        with open(veri / "gruplar.csv", newline="", encoding="utf-8") as f:
            adlar_csv = sorted(s["ad"] for s in csv.DictReader(f))
        adlar, d = _veri_oku(veri, adlar_csv)
    cikti = Path(cikti or FT_AGIRLIK)
    print(f"{len(d)} görüntü, cihaz: {_cihaz}, {epoch} epoch, lr {lr}, buyut {buyut:g}")
    model = _egit(d, epoch, crop, per_img, batch, lr, seed, agirlik0=agirlik0, buyut=buyut)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), cikti)
    print("Yazıldı:", cikti)


def capraz_dogrulama(veri=None, cikti=None, agirlik0=AGIRLIK, k=8, buyut=1.0, epoch=40, seed=0):
    """Sahne gruplarına göre k-katlı çapraz doğrulama: her görüntü, kendi sahnesini HİÇ görmemiş bir modelle tahmin edilir.
    Tarif ince_ayar ile aynı (sabit). epoch=0: sıfır-atış taban çizgisi.
    Çıktı: <cikti>/<ad>_p.png (olasılık*255) ve <ad>_maske.png (0/255, eşik 0.5). Puanlama ayrı (ucak_olcum.py)."""
    import csv
    from sklearn.model_selection import GroupKFold
    veri = Path(veri or FT34)
    cikti = Path(cikti or ROOT / "results" / "cv" / f"buyut{buyut:g}_ep{epoch}")
    cikti.mkdir(parents=True, exist_ok=True)
    with open(veri / "gruplar.csv", newline="", encoding="utf-8") as f:
        grup = {s["ad"]: s["grup"] for s in csv.DictReader(f)}
    adlar, d = _veri_oku(veri, sorted(grup))
    katlar = list(GroupKFold(n_splits=k).split(adlar, groups=[grup[a] for a in adlar]))
    print(f"{len(adlar)} görüntü, {len(set(grup.values()))} sahne grubu, {k} kat, buyut {buyut:g}, epoch {epoch}, cihaz {_cihaz}")
    for no, (tr, te) in enumerate(katlar, 1):
        print(f"kat {no}/{k}: eğitim {len(tr)}, sınama {len(te)} ({', '.join(adlar[i] for i in te)})", flush=True)
        model = _egit([d[i] for i in tr], epoch=epoch, seed=seed, agirlik0=agirlik0, buyut=buyut)
        for i in te:
            p = _olasilik_model(model, d[i][0], buyut)
            cv2.imwrite(str(cikti / f"{adlar[i]}_p.png"), (p * 255).round().astype(np.uint8))
            cv2.imwrite(str(cikti / f"{adlar[i]}_maske.png"), ((p >= ESIK) * 255).astype(np.uint8))
        del model
        if _cihaz == "cuda":
            torch.cuda.empty_cache()
    print("Yazıldı:", cikti)


if __name__ == "__main__":
    import sys
    a = sys.argv

    def arg(ad, tur, varsayilan):
        return tur(a[a.index(ad) + 1]) if ad in a else varsayilan

    if "--ince-ayar" in a:
        ince_ayar(epoch=arg("--epoch", int, 40), veri=arg("--veri", str, None),
                  cikti=arg("--cikti", str, None), agirlik0=arg("--agirlik", str, AGIRLIK),
                  buyut=arg("--buyut", float, 1.0))
    elif "--cv" in a:
        capraz_dogrulama(veri=arg("--veri", str, None), cikti=arg("--cikti", str, None),
                         agirlik0=arg("--agirlik", str, AGIRLIK), k=arg("--k", int, 8),
                         buyut=arg("--buyut", float, 1.0), epoch=arg("--epoch", int, 40))