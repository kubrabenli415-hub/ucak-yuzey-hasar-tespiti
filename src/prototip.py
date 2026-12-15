"""H4 prototipi: bir uçak yüzeyi fotoğrafında çatlak şüpheli bölgeleri bulup işaretler.

Çalıştır:
  python src/prototip.py <görüntü>                   # tek görüntü
  python src/prototip.py <klasör> --en-fazla 5       # klasördeki ilk 5 görüntü
Çıktı: results/prototip/<ad>_sonuc.png  (sol: görüntü, sağ: çatlak şüpheli bölgeler kırmızı)

Motor: uçak ayar kümesinde ince ayarlanmış U-Net (eşik 0.5 sabit).
Uyarı: ÖN TARAMA prototipidir. Uçak testinde (13 gerçek çatlaklı görüntü) F1 (2 px tol.) 0.377,
çatlaksız görüntülerin 11/27'sinde yanlış alarm verdi; güvenilir denetim aracı değildir,
şüpheli bölgeyi insan uzmana işaret eder.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import unet_crack
from ucak_olcum import tahmin_et_unet_ft, YANLIS_ALARM_ORANI

ROOT = Path(__file__).resolve().parents[1]
CIKTI = ROOT / "results" / "prototip"


def isle(yol):
    img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if img is None:
        print(f"{yol.name}: okunamadı")
        return None
    t0 = time.perf_counter()
    gri, maske = tahmin_et_unet_ft(img)
    sure = time.perf_counter() - t0
    kucuk = cv2.resize(img, (gri.shape[1], gri.shape[0]), interpolation=cv2.INTER_AREA)
    oran = float(maske.mean())
    bolge = cv2.connectedComponents(maske.astype(np.uint8))[0] - 1
    suphe = oran > YANLIS_ALARM_ORANI

    kirmizi = kucuk.copy()
    kirmizi[maske > 0] = (0, 0, 255)
    isaretli = cv2.addWeighted(kucuk, 0.4, kirmizi, 0.6, 0)
    etiket = "CATLAK SUPHESI" if suphe else "TEMIZ"
    cv2.putText(isaretli, etiket, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255) if suphe else (0, 160, 0), 2)
    CIKTI.mkdir(parents=True, exist_ok=True)
    cikti_yolu = CIKTI / f"{yol.stem}_sonuc.png"
    cv2.imwrite(str(cikti_yolu), np.hstack([kucuk, isaretli]))
    durum = "çatlak şüphesi VAR" if suphe else "çatlak şüphesi yok"
    print(f"{yol.name}: {durum} | işaretli alan %{100 * oran:.2f} | bölge sayısı {bolge} | {sure:.2f} sn")
    return sure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi", help="görüntü dosyası veya klasör")
    ap.add_argument("--en-fazla", type=int, default=0, help="klasörde işlenecek en fazla görüntü")
    a = ap.parse_args()
    g = Path(a.girdi)
    dosyalar = [g] if g.is_file() else sorted(p for p in g.iterdir()
                                             if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if a.en_fazla:
        dosyalar = dosyalar[:a.en_fazla]
    t0 = time.perf_counter()
    unet_crack.yukle(unet_crack.FT_AGIRLIK)
    print(f"Model yüklendi ({time.perf_counter() - t0:.1f} sn, bir kez)\n")
    sureler = [s for s in (isle(p) for p in dosyalar) if s is not None]
    if sureler:
        print(f"\nOrtalama {np.mean(sureler):.2f} sn / görüntü (H4 hedefi < 2 sn). Çıktılar: {CIKTI}")


if __name__ == "__main__":
    main()