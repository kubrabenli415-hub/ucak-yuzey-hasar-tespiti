"""Roboflow COCO dışa aktarımlarında kutusu olmayan (hasarsız aday) görüntüleri listeler."""
import json, re, sys
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

KOK = Path("data/raw/aircraft_roboflow")
MIN_KENAR = 400
SAYFA = 24

def anahtar(ad):
    # Roboflow son ekini at: IMG_2023_jpg.rf.xxxx.jpg -> IMG_2023
    return re.sub(r"_(jpg|jpeg|png)\.rf\..*$", "", ad, flags=re.I)

satirlar = []
for js in sorted(KOK.rglob("_annotations.coco.json")):
    d = json.loads(js.read_text(encoding="utf-8"))
    kutulu = {a["image_id"] for a in d["annotations"]}
    for im in d["images"]:
        if im["id"] in kutulu:
            continue
        if min(im["width"], im["height"]) < MIN_KENAR:
            continue
        satirlar.append({"kaynak": js.parts[-4] if len(js.parts) > 3 else js.parent.name,
                         "yol": str(js.parent / im["file_name"]),
                         "dosya": im["file_name"],
                         "anahtar": anahtar(im["file_name"]),
                         "W": im["width"], "H": im["height"]})

df = pd.DataFrame(satirlar)
if df.empty:
    print("Aday yok"); sys.exit()
n0 = len(df)
df = df.drop_duplicates("anahtar").reset_index(drop=True)
df.insert(0, "no", range(1, len(df) + 1))
df.to_csv("docs/clean_candidates.csv", index=False, encoding="utf-8-sig")
print(f"Kutusuz görüntü (>= {MIN_KENAR}px): {n0}, tekilleştirince: {len(df)}")
print(df.groupby("kaynak").size())

for s in range(0, len(df), SAYFA):
    parca = df.iloc[s:s + SAYFA]
    fig, ax = plt.subplots(4, 6, figsize=(18, 11))
    for a in ax.ravel():
        a.axis("off")
    for a, (_, r) in zip(ax.ravel(), parca.iterrows()):
        im = cv2.imread(r["yol"])
        if im is None:
            continue
        a.imshow(cv2.cvtColor(cv2.resize(im, (320, int(320 * im.shape[0] / im.shape[1]))), cv2.COLOR_BGR2RGB))
        a.set_title(f"{r['no']}  {r['anahtar'][:22]}", fontsize=8)
    fig.tight_layout()
    cikti = f"docs/clean_candidates_{s // SAYFA + 1}.png"
    fig.savefig(cikti, dpi=70)
    plt.close(fig)
    print("yazıldı:", cikti)
    