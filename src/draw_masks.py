"""Gerçek uçak görüntüleri için piksel maskesi çizim aracı (OpenCV penceresi).

Çalıştır:  python src/draw_masks.py

Maske kodları: 0 arka plan, 1 çatlak, 2 boya kabarması, 3 korozyon.
Maskeler data/raw/aircraft_real/masks/ucak_NNN.png olarak kaydedilir (orijinal boyutta).
Hasarsız görüntülerin maskesi otomatik boş (0) yazılır.
Daha önce maskesi olan görüntüler atlanır; kaldığın yerden devam edersin.

Fare:  sol tuş sürükle = fırça   |   sağ tuş sürükle = silgi
Klavye:
  1 / 2 / 3   sınıf seç (çatlak / boya kabarması / korozyon)
  [  ve  ]    fırça küçült / büyüt
  p           çokgen modu aç/kapa: sol tık = köşe ekle, sağ tık = kapat ve doldur, x = iptal
  z           son işlemi geri al
  c           bu görüntünün maskesini temizle
  n veya boşluk  kaydet, sonraki
  b           kaydet, önceki
  q           kaydet ve çık
"""
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "raw" / "aircraft_real" / "images"
MASK_DIR = ROOT / "data" / "raw" / "aircraft_real" / "masks"
CSV_YOL = ROOT / "docs" / "aircraft_sources.csv"

SINIF_KOD = {"catlak": 1, "boya": 2, "korozyon": 3}
RENK = {1: (0, 0, 255), 2: (0, 255, 255), 3: (0, 128, 255)}   # BGR
ISIM = {1: "catlak", 2: "boya kabarmasi", 3: "korozyon"}
MAX_W, MAX_H = 1500, 640
PENCERE = "maske ciz"


def hasar_haritasi():
    harita = {}
    with open(CSV_YOL, newline="", encoding="utf-8-sig") as f:
        for s in csv.DictReader(f):
            harita[Path(s["dosya_adi"]).stem] = s["hasar_turu"]
    return harita


def isle(yol, varsayilan_sinif, sira_bilgi):
    """Tek görüntüyü işler. 'n', 'b' veya 'q' döndürür."""
    img = cv2.imread(str(yol))
    h, w = img.shape[:2]
    olcek = min(1.0, MAX_W / w, MAX_H / h)
    gw, gh = int(w * olcek), int(h * olcek)
    goster = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)

    mask_yol = MASK_DIR / (yol.stem + ".png")
    mask = None
    if mask_yol.exists():
        mask = cv2.imread(str(mask_yol), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (h, w):
        mask = np.zeros((h, w), np.uint8)

    d = {"sinif": varsayilan_sinif, "r": 3, "cizim": None, "imlec": (0, 0),
         "poli": False, "noktalar": [], "geri": deque(maxlen=15), "mask": mask}

    def kalinlik():
        return max(1, int(round(2 * d["r"] / olcek)))

    def tam(x, y):
        return int(round(x / olcek)), int(round(y / olcek))

    def fare(olay, x, y, bayrak, _):
        d["imlec"] = (x, y)
        m = d["mask"]
        if d["poli"]:
            if olay == cv2.EVENT_LBUTTONDOWN:
                d["noktalar"].append((x, y))
            elif olay == cv2.EVENT_RBUTTONDOWN and len(d["noktalar"]) >= 3:
                d["geri"].append(m.copy())
                pts = np.array([tam(*p) for p in d["noktalar"]], np.int32)
                cv2.fillPoly(m, [pts], d["sinif"])
                d["noktalar"] = []
            return
        if olay in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            d["geri"].append(m.copy())
            d["cizim"] = d["sinif"] if olay == cv2.EVENT_LBUTTONDOWN else 0
            d["onceki"] = tam(x, y)
            cv2.circle(m, d["onceki"], kalinlik() // 2, d["cizim"], -1)
        elif olay == cv2.EVENT_MOUSEMOVE and d["cizim"] is not None:
            p = tam(x, y)
            cv2.line(m, d["onceki"], p, d["cizim"], kalinlik())
            d["onceki"] = p
        elif olay in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            d["cizim"] = None

    cv2.namedWindow(PENCERE, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(PENCERE, fare)

    while True:
        kare = goster.copy()
        mk = cv2.resize(d["mask"], (gw, gh), interpolation=cv2.INTER_NEAREST)
        for kod, renk in RENK.items():
            sec = mk == kod
            if sec.any():
                kare[sec] = (0.5 * kare[sec] + 0.5 * np.array(renk)).astype(np.uint8)
        for i, p in enumerate(d["noktalar"]):
            cv2.circle(kare, p, 3, (255, 0, 0), -1)
            if i:
                cv2.line(kare, d["noktalar"][i - 1], p, (255, 0, 0), 1)
        if not d["poli"]:
            cv2.circle(kare, d["imlec"], d["r"], RENK[d["sinif"]], 1)
        mod = "COKGEN" if d["poli"] else "FIRCA"
        yazi = f"{sira_bilgi} {yol.name} | {mod} | sinif {d['sinif']}={ISIM[d['sinif']]} | r={d['r']}"
        cv2.rectangle(kare, (0, 0), (gw, 22), (0, 0, 0), -1)
        cv2.putText(kare, yazi, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(PENCERE, kare)

        tus = cv2.waitKey(20) & 0xFF
        if tus == 255:
            continue
        ch = chr(tus) if tus < 128 else ""
        if ch in "123":
            d["sinif"] = int(ch)
        elif ch == "[":
            d["r"] = max(1, d["r"] - 1)
        elif ch == "]":
            d["r"] = min(60, d["r"] + 1)
        elif ch == "p":
            d["poli"] = not d["poli"]
            d["noktalar"] = []
        elif ch == "x":
            d["noktalar"] = []
        elif ch == "z" and d["geri"]:
            d["mask"] = d["geri"].pop()
        elif ch == "c":
            d["geri"].append(d["mask"].copy())
            d["mask"] = np.zeros((h, w), np.uint8)
        elif ch in ("n", " ", "b", "q"):
            cv2.imwrite(str(mask_yol), d["mask"])
            return "n" if ch == " " else ch


def main():
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    harita = hasar_haritasi()
    yollar = sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    ciz = []
    for yol in yollar:
        hasar = harita.get(yol.stem, "yok")
        mask_yol = MASK_DIR / (yol.stem + ".png")
        if hasar == "yok":
            if not mask_yol.exists():
                h, w = cv2.imread(str(yol)).shape[:2]
                cv2.imwrite(str(mask_yol), np.zeros((h, w), np.uint8))
                print("bos maske yazildi (hasarsiz):", mask_yol.name)
        else:
            ciz.append((yol, SINIF_KOD[hasar]))

    kalan = [i for i, (yol, _) in enumerate(ciz) if not (MASK_DIR / (yol.stem + ".png")).exists()]
    print(f"Cizilecek: {len(ciz)} goruntu, maskesi olmayan: {len(kalan)}")
    if not kalan:
        print("Hepsi tamam.")
        return

    i = kalan[0]
    while 0 <= i < len(ciz):
        yol, sinif = ciz[i]
        sonuc = isle(yol, sinif, f"[{i + 1}/{len(ciz)}]")
        if sonuc == "q":
            break
        i += -1 if sonuc == "b" else 1
    cv2.destroyAllWindows()
    biten = sum(1 for yol, _ in ciz if (MASK_DIR / (yol.stem + ".png")).exists())
    print(f"Maskesi olan: {biten}/{len(ciz)}")


if __name__ == "__main__":
    main()