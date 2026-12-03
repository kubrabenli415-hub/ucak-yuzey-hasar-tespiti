"""Defect injection denemesi: SDNET2018'in çatlaksız yamalarına sentetik hasar ekler.

Çıktılar:
  data/synthetic/images/   hasarlı görüntüler (PNG)
  data/synthetic/masks/    sınıf kodlu maskeler (0 arka plan, 1 çatlak, 2 kabarma, 3 korozyon)
  data/synthetic/demo_metadata.csv
  docs/defect_injection_ornekler.png, docs/defect_injection_maskeler.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import cv2

from inject_defects import inject, CRACK, BLISTER, CORROSION

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
SD_BASE = ROOT / "data" / "raw" / "sdnet2018"
OUT_IMG = ROOT / "data" / "synthetic" / "images"
OUT_MSK = ROOT / "data" / "synthetic" / "masks"
DOCS = ROOT / "docs"

SEED = 42
N_PER_SURFACE = 4   # her yüzey türünden (D, P, W) kaç taban görüntü
VARYANTLAR = [
    ("catlak", [CRACK]),
    ("kabarma", [BLISTER]),
    ("korozyon", [CORROSION]),
    ("karma", [CORROSION, BLISTER, CRACK]),
]

OUT_IMG.mkdir(parents=True, exist_ok=True)
OUT_MSK.mkdir(parents=True, exist_ok=True)

# 1) Çatlaksız taban görüntüleri seç (geliştirme alt kümesinden)
df = pd.read_csv(SPLITS / "sdnet2018_dev.csv")
df = df[df["etiket"] == 0]
tabanlar = []
for yuzey in ["D", "P", "W"]:
    alt = df[df["yuzey"] == yuzey]
    tabanlar.append(alt.sample(min(N_PER_SURFACE, len(alt)), random_state=SEED))
tabanlar = pd.concat(tabanlar).reset_index(drop=True)
print(f"Taban görüntü: {len(tabanlar)}")

# 2) Her tabana her varyantı uygula
kayitlar, gosterim = [], {}
for i, satir in tabanlar.iterrows():
    img = cv2.imread(str(SD_BASE / satir["yol"]), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(satir["yol"])
    gosterim[i] = {"orijinal": (img, np.zeros(img.shape[:2], np.uint8))}
    for k, (ad, kinds) in enumerate(VARYANTLAR):
        seed = SEED + 1000 * i + k
        out, label = inject(img, kinds, np.random.default_rng(seed))
        dosya = f"demo_{i:02d}_{ad}.png"
        cv2.imwrite(str(OUT_IMG / dosya), out)
        cv2.imwrite(str(OUT_MSK / dosya), label)
        kayitlar.append({"dosya": dosya, "taban": satir["yol"], "yuzey": satir["yuzey"],
                         "tur": ad, "seed": seed,
                         "hasar_orani": round(float((label > 0).mean()), 4)})
        gosterim[i][ad] = (out, label)

meta = pd.DataFrame(kayitlar)
meta.to_csv(ROOT / "data" / "synthetic" / "demo_metadata.csv", index=False, encoding="utf-8")
print(f"Üretilen görüntü: {len(meta)}")
print(meta.groupby("tur")["hasar_orani"].agg(["min", "mean", "max"]).round(4))

# 3) Figürler: her yüzey türünden bir taban
secilen = [tabanlar.index[tabanlar["yuzey"] == y][0] for y in ["D", "P", "W"]]
sutunlar = ["orijinal"] + [v[0] for v in VARYANTLAR]
baslik = {"orijinal": "Orijinal", "catlak": "Çatlak", "kabarma": "Boya kabarması",
          "korozyon": "Korozyon", "karma": "Karma"}
cmap = ListedColormap(["black", "red", "dodgerblue", "orange"])

for tur, dosya_adi in [("goruntu", "defect_injection_ornekler.png"),
                       ("maske", "defect_injection_maskeler.png")]:
    fig, ek = plt.subplots(len(secilen), len(sutunlar), figsize=(3.2 * len(sutunlar), 3.2 * len(secilen)))
    for r, i in enumerate(secilen):
        for c, ad in enumerate(sutunlar):
            ax = ek[r, c]
            img, label = gosterim[i][ad]
            if tur == "goruntu":
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                ax.imshow(label, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
            if r == 0:
                ax.set_title(baslik[ad], fontsize=10)
            ax.axis("off")
    if tur == "maske":
        fig.suptitle("Hasar maskeleri (kırmızı: çatlak, mavi: kabarma, turuncu: korozyon)")
    else:
        fig.suptitle("Sentetik hasar ekleme örnekleri (SDNET2018 çatlaksız yamaları)")
    plt.tight_layout()
    plt.savefig(DOCS / dosya_adi, dpi=120)
    plt.close(fig)
    print("Kaydedildi:", DOCS / dosya_adi)
    