"""docs/clean_candidates.csv'deki numaralara göre görüntüleri klasörlere kopyalar."""
import shutil, sys
from pathlib import Path
import pandas as pd

HEDEF = {
    "panel": "data/raw/aircraft_incoming/_hasarsiz",
    "taban": "data/raw/aircraft_incoming/_taban",
    "pas":   "data/raw/aircraft_incoming/corrosion",
}
tur, nolar = sys.argv[1], [int(x) for x in sys.argv[2:]]
df = pd.read_csv("docs/clean_candidates.csv")
hedef = Path(HEDEF[tur])
hedef.mkdir(parents=True, exist_ok=True)
for n in nolar:
    r = df[df["no"] == n].iloc[0]
    shutil.copy2(r["yol"], hedef / r["dosya"])
    print(tur, n, "->", hedef / r["dosya"])