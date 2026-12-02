"""Ön işleme adımlarını yan yana gösteren figür üretir (docs/ altına)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2

from preprocess import preprocess

# --- Deneme ayarları: sadece burayı değiştir ---
CFG = {"illum_correction": True}
TAG = "isik"
# ------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
SD_BASE = ROOT / "data" / "raw" / "sdnet2018"
CR_BASE = ROOT / "data" / "raw" / "crack500" / "CRACK500"
SEED = 42

# Örnekleri seç: 1 Crack500, 1 çatlaklı SDNET kaldırım, 1 çatlaksız SDNET duvar
satirlar = (SPLITS / "crack500_train.txt").read_text(encoding="utf-8").split("\n")
ciftler = [s.split() for s in satirlar if s.strip()]
rng = np.random.default_rng(SEED)
cr_yol = CR_BASE / ciftler[int(rng.integers(len(ciftler)))][0]

df = pd.read_csv(SPLITS / "sdnet2018_train.csv")
sd1 = df[(df["yuzey"] == "P") & (df["etiket"] == 1)].sample(1, random_state=SEED).iloc[0]["yol"]
sd2 = df[(df["yuzey"] == "W") & (df["etiket"] == 0)].sample(1, random_state=SEED).iloc[0]["yol"]

ornekler = [
    ("Crack500", cr_yol),
    ("SDNET kaldırım\n(çatlaklı)", SD_BASE / sd1),
    ("SDNET duvar\n(çatlaksız)", SD_BASE / sd2),
]

sonuclar = []
for ad, yol in ornekler:
    img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(yol)
    _, adimlar = preprocess(img, CFG, return_steps=True)
    sonuclar.append((ad, adimlar))

n = len(sonuclar[0][1])
fig, eksenler = plt.subplots(len(sonuclar), n, figsize=(3.4 * n, 3.0 * len(sonuclar)))
for r, (ad, adimlar) in enumerate(sonuclar):
    for c, (baslik, im) in enumerate(adimlar.items()):
        ax = eksenler[r, c]
        if im.ndim == 3:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)  # sabit aralık, dürüst karşılaştırma
        if r == 0:
            ax.set_title(baslik, fontsize=9)
        if c == 0:
            ax.text(-0.04, 0.5, ad, transform=ax.transAxes, rotation=90,
                    va="center", ha="right", fontsize=9)
        ax.axis("off")
fig.suptitle(f"Ön işleme adımları (ayar: {TAG})")
plt.tight_layout()
cikti = ROOT / "docs" / f"onisleme_{TAG}.png"
plt.savefig(cikti, dpi=130)
print("Kaydedildi:", cikti)