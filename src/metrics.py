"""Çatlak bölütleme için ölçüm fonksiyonları: kesinlik, duyarlılık, F1, IoU.

Çalıştır (kendi kendini sınar, veri gerekmez):  python src/metrics.py

İki tanım hesaplanır:
  sıkı     : pikseller tam üst üste gelmeli.
  toleranslı: tahmin, gerçek çatlağa en çok TOL piksel uzaktaysa doğru sayılır
              (çatlak çok ince olduğu için 1-2 piksellik kayma hata sayılmaz).
Başka dosyalar kullanır:  from metrics import degerlendir, toplu_ozet
"""
import cv2
import numpy as np

TOL = 2  # piksel


def _ikili(m):
    """Maskeyi True/False dizisine çevirir (0 dışındaki her değer çatlak)."""
    return np.asarray(m) > 0


def _genislet(m, r):
    """True piksellerini r piksel her yöne büyütür."""
    if r <= 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def _oran(pay, payda):
    return float(pay) / float(payda) if payda > 0 else 0.0


def _f1(kes, duy):
    return 2 * kes * duy / (kes + duy) if (kes + duy) > 0 else 0.0


def degerlendir(tahmin, gercek, tol=TOL):
    """Tek görüntü için sayımları ve oranları döndürür.

    Sayımlar (toplu hesap için) ve oranlar birlikte verilir:
      tp, fp, fn          sıkı tanım
      tp_k, tp_d          toleranslı: tahminden doğru olanlar, gerçekten bulunanlar
      kesinlik, duyarlilik, f1, iou                     sıkı
      kesinlik_tol, duyarlilik_tol, f1_tol              toleranslı
    """
    t, g = _ikili(tahmin), _ikili(gercek)
    if t.shape != g.shape:
        raise ValueError(f"boyut uyuşmuyor: tahmin {t.shape}, gerçek {g.shape}")
    tp = int((t & g).sum())
    fp = int((t & ~g).sum())
    fn = int((~t & g).sum())
    kes, duy = _oran(tp, tp + fp), _oran(tp, tp + fn)
    tp_k = int((t & _genislet(g, tol)).sum())      # tahminin gerçeğe yakın kısmı
    tp_d = int((g & _genislet(t, tol)).sum())      # gerçeğin tahmine yakın kısmı
    kes_t, duy_t = _oran(tp_k, int(t.sum())), _oran(tp_d, int(g.sum()))
    return {"tp": tp, "fp": fp, "fn": fn, "tp_k": tp_k, "tp_d": tp_d,
            "tahmin_px": int(t.sum()), "gercek_px": int(g.sum()),
            "kesinlik": kes, "duyarlilik": duy, "f1": _f1(kes, duy), "iou": _oran(tp, tp + fp + fn),
            "kesinlik_tol": kes_t, "duyarlilik_tol": duy_t, "f1_tol": _f1(kes_t, duy_t)}


def toplu_ozet(sonuclar):
    """Görüntü başına sonuç listesinden iki özet çıkarır.

    ortalama : her görüntünün F1/IoU değerinin ortalaması (her görüntü eşit ağırlık)
    birlesik : tüm pikselleri toplayıp tek F1/IoU hesaplar (büyük çatlaklar daha ağır basar)
    Çatlaksız görüntüde ikisi de 0 olur; bu yüzden ortalama hesabına yalnızca gerçek maskesi
    dolu görüntüler girer (n_catlakli).
    """
    dolu = [s for s in sonuclar if s["gercek_px"] > 0]
    ort = lambda anahtar: float(np.mean([s[anahtar] for s in dolu])) if dolu else 0.0
    toplam = lambda anahtar: sum(s[anahtar] for s in sonuclar)
    tp, fp, fn = toplam("tp"), toplam("fp"), toplam("fn")
    kes, duy = _oran(tp, tp + fp), _oran(tp, tp + fn)
    kes_t = _oran(toplam("tp_k"), toplam("tahmin_px"))
    duy_t = _oran(toplam("tp_d"), toplam("gercek_px"))
    return {"n": len(sonuclar), "n_catlakli": len(dolu),
            "ortalama_f1": ort("f1"), "ortalama_iou": ort("iou"), "ortalama_f1_tol": ort("f1_tol"),
            "birlesik_f1": _f1(kes, duy), "birlesik_iou": _oran(tp, tp + fp + fn),
            "birlesik_f1_tol": _f1(kes_t, duy_t)}


def _sinama():
    """Elle hesaplanabilen örneklerle fonksiyonları sınar."""
    g = np.zeros((20, 20), np.uint8)
    g[10, 2:18] = 255                      # 16 piksellik yatay çizgi (gerçek)
    mukemmel = degerlendir(g, g)
    assert mukemmel["f1"] == 1.0 and mukemmel["iou"] == 1.0, mukemmel
    bos = degerlendir(np.zeros_like(g), g)
    assert bos["f1"] == 0.0 and bos["duyarlilik"] == 0.0, bos
    kayik = np.zeros_like(g)
    kayik[11, 2:18] = 255                  # 1 piksel aşağı kaymış aynı çizgi
    k = degerlendir(kayik, g)
    assert k["f1"] == 0.0 and k["iou"] == 0.0, k           # sıkı tanımda hiç örtüşme yok
    assert k["f1_tol"] == 1.0, k                           # toleranslı tanımda tam isabet
    yarim = np.zeros_like(g)
    yarim[10, 2:10] = 255                  # çizginin yalnızca ilk yarısı (8 piksel)
    y = degerlendir(yarim, g)
    assert abs(y["kesinlik"] - 1.0) < 1e-9 and abs(y["duyarlilik"] - 0.5) < 1e-9, y
    assert abs(y["iou"] - 0.5) < 1e-9 and abs(y["f1"] - 2 / 3) < 1e-9, y
    ozet = toplu_ozet([mukemmel, bos])
    assert ozet["n"] == 2 and ozet["n_catlakli"] == 2 and abs(ozet["ortalama_f1"] - 0.5) < 1e-9, ozet
    print("Mükemmel   : F1=%.2f IoU=%.2f" % (mukemmel["f1"], mukemmel["iou"]))
    print("Hiç yok    : F1=%.2f" % bos["f1"])
    print("1 px kaymış: sıkı F1=%.2f  toleranslı F1=%.2f" % (k["f1"], k["f1_tol"]))
    print("Yarısı     : kesinlik=%.2f duyarlılık=%.2f F1=%.2f IoU=%.2f"
          % (y["kesinlik"], y["duyarlilik"], y["f1"], y["iou"]))
    print("Tüm sınamalar geçti.")


if __name__ == "__main__":
    _sinama()

    

def bootstrap_ci(sonuclar, anahtar="birlesik_f1_tol", n=1000, seed=0):
    """Görüntü düzeyinde bootstrap ile %95 güven aralığı (birleşik metrikler için)."""
    import numpy as _np
    rng = _np.random.default_rng(seed)
    k = len(sonuclar)
    degerler = [toplu_ozet([sonuclar[i] for i in rng.integers(0, k, k)])[anahtar] for _ in range(n)]
    return float(_np.percentile(degerler, 2.5)), float(_np.percentile(degerler, 97.5))