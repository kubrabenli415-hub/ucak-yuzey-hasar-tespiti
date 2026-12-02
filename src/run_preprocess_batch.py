"""Ön işleme hattını örnek bir kümede toplu çalıştırır ve kontrol eder."""
from pathlib import Path
from collections import Counter
import time

import numpy as np
import pandas as pd
import cv2

from preprocess import preprocess, preprocess_mask

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
SD_BASE = ROOT / "data" / "raw" / "sdnet2018"
CR_BASE = ROOT / "data" / "raw" / "crack500" / "CRACK500"
OUT = ROOT / "data" / "processed"
N = 100
SEED = 42


def rapor(ad, sureler, sekiller, hata):
    print(f"\n=== {ad} ===")
    print(f"İşlenen: {len(sureler)}  |  hata: {hata}")
    if sureler:
        print(f"Ortalama süre: {1000 * np.mean(sureler):.1f} ms/görüntü")
        print("Çıktı boyutları (yükseklik, genişlik):", Counter(sekiller).most_common(4))


# ---------- Crack500 (görüntü + maske) ----------
(OUT / "crack500").mkdir(parents=True, exist_ok=True)
satirlar = (SPLITS / "crack500_train.txt").read_text(encoding="utf-8").split("\n")
ciftler = [s.split() for s in satirlar if s.strip()]
rng = np.random.default_rng(SEED)
secim = [ciftler[i] for i in rng.choice(len(ciftler), N, replace=False)]

sureler, sekiller, hata = [], [], 0
for img_yol, mask_yol in secim:
    try:
        img = cv2.imread(str(CR_BASE / img_yol), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(CR_BASE / mask_yol), cv2.IMREAD_UNCHANGED)
        t0 = time.perf_counter()
        gri = preprocess(img)
        m = preprocess_mask(mask)
        sureler.append(time.perf_counter() - t0)
        assert gri.shape == m.shape, f"boyut uyuşmuyor: {gri.shape} {m.shape}"
        assert gri.dtype == np.uint8
        assert set(np.unique(m)) <= {0, 1}
        sekiller.append(gri.shape)
        ad = Path(img_yol).stem
        cv2.imwrite(str(OUT / "crack500" / f"{ad}.png"), gri)
        cv2.imwrite(str(OUT / "crack500" / f"{ad}_mask.png"), m * 255)
    except Exception as e:
        hata += 1
        print("HATA:", img_yol, e)
rapor("Crack500", sureler, sekiller, hata)

# ---------- SDNET2018 (görüntü) ----------
(OUT / "sdnet2018").mkdir(parents=True, exist_ok=True)
df = pd.read_csv(SPLITS / "sdnet2018_train.csv").sample(N, random_state=SEED)

sureler, sekiller, hata = [], [], 0
for yol in df["yol"]:
    try:
        img = cv2.imread(str(SD_BASE / yol), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        gri = preprocess(img)
        sureler.append(time.perf_counter() - t0)
        assert gri.dtype == np.uint8
        sekiller.append(gri.shape)
        ad = Path(yol).with_suffix("").as_posix().replace("/", "_")
        cv2.imwrite(str(OUT / "sdnet2018" / f"{ad}.png"), gri)
    except Exception as e:
        hata += 1
        print("HATA:", yol, e)
rapor("SDNET2018", sureler, sekiller, hata)

print("\nÇıktılar:", OUT)