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
def olasilik(bgr, agirlik=AGIRLIK):
    """Her piksel için çatlak olasılığı (float32, görüntüyle aynı boyut)."""
    model = yukle(agirlik)
    h, w = bgr.shape[:2]
    x = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - ORT) / STD
    ph, pw = (-h) % 32, (-w) % 32          # U-Net 32'nin katı boyut ister
    if ph or pw:
        x = cv2.copyMakeBorder(x, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(_cihaz)
    p = torch.sigmoid(model(t))[0, 0].cpu().numpy()
    return p[:h, :w]


def tahmin(bgr, esik=ESIK, agirlik=AGIRLIK):
    """0/255 uint8 çatlak maskesi."""
    return ((olasilik(bgr, agirlik) >= esik) * 255).astype(np.uint8)



# ---------------------------------------------------------------------------
# Uçak ince ayarı (fine-tune): Crack500 ağırlıklarından başlar, 14 görüntülük ayar kümesinde eğitir.
# Tarif ÖNCEDEN SABİT: ayar yapılmaz, "en iyi epoch" seçilmez (son epoch kaydedilir), test'e bakılmaz.
# Çalıştır:  python src/unet_crack.py --ince-ayar
# ---------------------------------------------------------------------------
FT_VERI = ROOT / "data" / "ucak_ft"
FT_AGIRLIK = ROOT / "models" / "unet_ucak_ft.pt"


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


def ince_ayar(epoch=40, crop=320, per_img=4, batch=8, lr=1e-4, seed=0):
    import time
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    adlar = sorted(p.stem for p in (FT_VERI / "images").glob("*.png"))
    veri = [(cv2.imread(str(FT_VERI / "images" / f"{a}.png"), cv2.IMREAD_COLOR),
             (cv2.imread(str(FT_VERI / "masks" / f"{a}.png"), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8))
            for a in adlar]
    print(f"{len(veri)} görüntü, cihaz: {_cihaz}, {epoch} epoch, lr {lr}")
    model = smp.Unet("resnet34", encoder_weights=None, classes=1)
    model.load_state_dict(torch.load(AGIRLIK, map_location="cpu"))
    model = model.to(_cihaz).train()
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
            toplam += float(kayip)
        print(f"epoch {ep:2d}/{epoch}  kayıp {toplam / adim_ep:.4f}  ({time.time() - t0:.0f} sn)", flush=True)
    FT_AGIRLIK.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), FT_AGIRLIK)
    print("Yazıldı:", FT_AGIRLIK)


if __name__ == "__main__":
    import sys
    if "--ince-ayar" in sys.argv:
        ince_ayar()