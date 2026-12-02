"""Raporun veri bölümü için örnek figürler üretir (docs/ altına kaydeder)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # ekran açmadan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
SD_BASE = ROOT / "data" / "raw" / "sdnet2018"
CR_BASE = ROOT / "data" / "raw" / "crack500" / "CRACK500"
DOCS = ROOT / "docs"
SEED = 42


def oku_rgb(yol):
    im = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(yol)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


# ---------- SDNET2018: her yüzey türü için çatlaklı ve çatlaksız örnek ----------
df = pd.read_csv(SPLITS / "sdnet2018_train.csv")
yuzey_ad = {"D": "Köprü tabliyesi (D)", "P": "Kaldırım (P)", "W": "Duvar (W)"}

fig, eksenler = plt.subplots(2, 3, figsize=(10, 7))
for sutun, y in enumerate(["D", "P", "W"]):
    for satir, etiket in enumerate([1, 0]):
        alt = df[(df["yuzey"] == y) & (df["etiket"] == etiket)]
        ornek = alt.sample(1, random_state=SEED).iloc[0]
        ax = eksenler[satir, sutun]
        ax.imshow(oku_rgb(SD_BASE / ornek["yol"]))
        durum = "çatlaklı" if etiket == 1 else "çatlaksız"
        ax.set_title(f"{yuzey_ad[y]}\n{durum}", fontsize=10)
        ax.axis("off")
fig.suptitle("SDNET2018 örnekleri (256x256)")
plt.tight_layout()
cikti = DOCS / "ornek_sdnet2018.png"
plt.savefig(cikti, dpi=130)
plt.close(fig)
print("Kaydedildi:", cikti)

# ---------- Crack500: görüntü, maske ve bindirme ----------
satirlar = (SPLITS / "crack500_train.txt").read_text(encoding="utf-8").split("\n")
ciftler = [s.split() for s in satirlar if s.strip()]
rng = np.random.default_rng(SEED)
secilen = [ciftler[i] for i in rng.choice(len(ciftler), 3, replace=False)]

fig, eksenler = plt.subplots(3, 3, figsize=(12, 9))
for sutun, (img_yol, mask_yol) in enumerate(secilen):
    img = oku_rgb(CR_BASE / img_yol)
    mask = cv2.imread(str(CR_BASE / mask_yol), cv2.IMREAD_UNCHANGED) > 0
    bindirme = img.copy()
    bindirme[mask] = (255, 0, 0)  # çatlak piksellerini kırmızı yap
    for satir, (gorsel, baslik) in enumerate(
        [(img, "Görüntü"), (mask, "Maske"), (bindirme, "Bindirme")]
    ):
        ax = eksenler[satir, sutun]
        ax.imshow(gorsel, cmap="gray" if gorsel.ndim == 2 else None)
        ax.set_title(baslik, fontsize=10)
        ax.axis("off")
fig.suptitle("Crack500 örnekleri (kırpılmış yamalar)")
plt.tight_layout()
cikti = DOCS / "ornek_crack500.png"
plt.savefig(cikti, dpi=130)
plt.close(fig)
print("Kaydedildi:", cikti)