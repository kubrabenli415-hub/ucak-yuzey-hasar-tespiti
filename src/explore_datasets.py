"""Veri kümelerini tarar: dosya sayıları, boyutlar, sınıf dağılımı."""
from pathlib import Path
from collections import Counter
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path):
    return [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT]


def summarize(name: str, folder: Path, sample_n: int = 200):
    imgs = list_images(folder)
    print(f"\n=== {name} ===")
    print(f"Klasör          : {folder}")
    print(f"Toplam görüntü  : {len(imgs)}")
    if not imgs:
        print("UYARI: görüntü bulunamadı, klasör yolunu kontrol et.")
        return None

    # Alt klasör bazında dağılım (sınıf/etiket bilgisi çoğu zaman buradadır)
    by_folder = Counter(p.parent.relative_to(folder).as_posix() for p in imgs)
    for k, v in sorted(by_folder.items()):
        print(f"  {k:<30} {v}")

    # Boyut dağılımı (hepsini okumak yerine örnekle)
    step = max(1, len(imgs) // sample_n)
    sizes = Counter()
    for p in imgs[::step]:
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is not None:
            sizes[(im.shape[1], im.shape[0])] += 1  # (genişlik, yükseklik)
    print("Boyut (ge x yü), örnek sayısı:")
    for s, c in sizes.most_common(5):
        print(f"  {s[0]} x {s[1]}  ->  {c}")

    return pd.DataFrame(
        {"yol": [p.relative_to(folder).as_posix() for p in imgs],
         "alt_klasor": [p.parent.relative_to(folder).as_posix() for p in imgs]}
    )


if __name__ == "__main__":
    out_dir = ROOT / "docs"
    out_dir.mkdir(exist_ok=True)

    for ad, klasor in [("SDNET2018", RAW / "sdnet2018"),
                       ("Crack500", RAW / "crack500")]:
        df = summarize(ad, klasor)
        if df is not None:
            df.to_csv(out_dir / f"{ad.lower()}_dosya_listesi.csv",
                      index=False, encoding="utf-8")
            print(f"Liste kaydedildi: docs/{ad.lower()}_dosya_listesi.csv")