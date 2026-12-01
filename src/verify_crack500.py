"""Crack500 ayrımını doğrular: listelenen her dosya var mı, maskeler nasıl."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "raw" / "crack500" / "CRACK500"
SPLITS = ROOT / "data" / "splits"

for ad in ["train", "val", "test"]:
    satirlar = (SPLITS / f"crack500_{ad}.txt").read_text(encoding="utf-8").split("\n")
    ciftler = [s.split() for s in satirlar if s.strip()]
    eksik = [c for c in ciftler
             if not (BASE / c[0]).exists() or not (BASE / c[1]).exists()]
    print(f"{ad:<5}: {len(ciftler)} çift, eksik dosya: {len(eksik)}")
    if eksik:
        print("   ilk eksik:", eksik[0])

# Örnek bir çiftin boyutunu ve maske değerlerini incele
img_yol, mask_yol = (SPLITS / "crack500_train.txt").read_text(
    encoding="utf-8").split("\n")[0].split()
img = cv2.imread(str(BASE / img_yol))
mask = cv2.imread(str(BASE / mask_yol), cv2.IMREAD_UNCHANGED)
print("\nÖrnek görüntü :", img_yol, img.shape)
print("Örnek maske   :", mask_yol, mask.shape)
print("Maske değerleri:", np.unique(mask))