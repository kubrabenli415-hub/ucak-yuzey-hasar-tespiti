"""SDNET2018 için kaynak-fotoğraf bazlı, sınıf oranını koruyan ayrım."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "raw" / "sdnet2018"
OUT = ROOT / "data" / "splits"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
DEV_FRAC = 0.05          # eğitimden ayrılacak geliştirme alt kümesi oranı
IMG_EXT = {".jpg", ".jpeg", ".png"}
BEKLENEN = {"CD", "UD", "CP", "UP", "CW", "UW"}

# 1) Tüm görüntüleri tara ve etiketleri klasör adından çıkar
kayitlar = []
for p in BASE.rglob("*"):
    if p.suffix.lower() not in IMG_EXT:
        continue
    klasor = p.parent.name.upper()
    if klasor not in BEKLENEN:
        continue
    kayitlar.append({
        "yol": p.relative_to(BASE).as_posix(),
        "yuzey": klasor[1],                       # D / P / W
        "etiket": 1 if klasor[0] == "C" else 0,   # 1 = çatlaklı
        "grup": f"{klasor[1]}_{p.stem.split('-')[0]}",  # kaynak fotoğraf
    })

df = pd.DataFrame(kayitlar)
if df.empty:
    raise SystemExit("Görüntü bulunamadı. Klasör adlarını (CD/UD/CP/UP/CW/UW) kontrol et.")

print(f"Toplam görüntü : {len(df)}")
print(f"Kaynak fotoğraf (grup) sayısı : {df['grup'].nunique()}  (beklenen ~230)")
print("\nYüzey x etiket dağılımı:")
print(pd.crosstab(df["yuzey"], df["etiket"]))

# 2) Grup bazlı, etiket oranını koruyan %80/%20 ayrım
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
egitim_idx, test_idx = next(sgkf.split(df, df["etiket"], groups=df["grup"]))
egitim, test = df.iloc[egitim_idx], df.iloc[test_idx]

# 3) Sızıntı kontrolü: aynı fotoğraf iki tarafta olmamalı
assert not (set(egitim["grup"]) & set(test["grup"])), "SIZINTI: ortak grup var!"

# 4) Eğitimden küçük geliştirme alt kümesi (yüzey ve etiket oranı korunur)
dev = egitim.groupby(["yuzey", "etiket"]).sample(frac=DEV_FRAC, random_state=SEED)

for ad, d in [("train", egitim), ("test", test), ("dev", dev)]:
    d.to_csv(OUT / f"sdnet2018_{ad}.csv", index=False, encoding="utf-8")
    print(f"\n{ad:<5}: {len(d):>6} görüntü | çatlaklı oranı: {d['etiket'].mean():.3f} "
          f"| grup: {d['grup'].nunique()}")
print("\nListeler kaydedildi: data/splits/sdnet2018_{train,test,dev}.csv")