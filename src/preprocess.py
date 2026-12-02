"""Ön işleme hattı: boyutlandırma, gri tonlama, gürültü azaltma, CLAHE.

Tüm parametreler DEFAULT_CONFIG içinde tutulur, başka yerde sabit sayı yazılmaz.
Kullanım:
    gri = preprocess(bgr_goruntu)
    gri = preprocess(bgr_goruntu, {"denoise": "gaussian"})
"""
from collections import OrderedDict

import cv2
import numpy as np

DEFAULT_CONFIG = {
    # 1) Boyutlandırma: en uzun kenar max_side'ı aşarsa küçült (büyütme yok)
    "max_side": 640,
    # 2) Işık düzeltme (arka plan bölme), varsayılan kapalı
    "illum_correction": False,
    "illum_sigma": 25,
    # 3) Gürültü azaltma: "median" | "gaussian" | "none"
    "denoise": "median",
    "median_ksize": 3,      # tek sayı olmalı
    "gaussian_ksize": 5,    # tek sayı olmalı
    # 4) Kontrast iyileştirme (CLAHE)
    "clahe": True,
    "clahe_clip": 1.0,
    "clahe_tile": 8,
}


def resize_max_side(img, max_side, interpolation=cv2.INTER_AREA):
    """En uzun kenar max_side'dan büyükse en-boy oranını koruyarak küçült."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    yeni_boyut = (int(round(w * scale)), int(round(h * scale)))  # (genişlik, yükseklik)
    return cv2.resize(img, yeni_boyut, interpolation=interpolation)


def correct_illumination(gray, sigma):
    """Düzensiz aydınlatmayı azaltır: görüntüyü bulanık arka plana böler."""
    g = gray.astype(np.float32)
    arka_plan = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma)
    sonuc = g / (arka_plan + 1e-6) * float(arka_plan.mean())
    return np.clip(sonuc, 0, 255).astype(np.uint8)


def denoise(gray, c):
    yontem = c["denoise"]
    if yontem == "median":
        return cv2.medianBlur(gray, c["median_ksize"])
    if yontem == "gaussian":
        k = c["gaussian_ksize"]
        return cv2.GaussianBlur(gray, (k, k), 0)
    if yontem == "none":
        return gray
    raise ValueError(f"Bilinmeyen denoise yöntemi: {yontem}")


def preprocess(img_bgr, cfg=None, return_steps=False):
    """BGR (ya da gri) görüntüyü işler, uint8 gri görüntü döndürür."""
    c = {**DEFAULT_CONFIG, **(cfg or {})}
    adimlar = OrderedDict()

    img = resize_max_side(img_bgr, c["max_side"], cv2.INTER_AREA)
    adimlar["1 Boyutlandırma"] = img

    gri = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    adimlar["2 Gri tonlama"] = gri

    if c["illum_correction"]:
        gri = correct_illumination(gri, c["illum_sigma"])
        adimlar["3 Işık düzeltme"] = gri

    if c["denoise"] != "none":
        gri = denoise(gri, c)
        adimlar["4 Gürültü azaltma"] = gri

    if c["clahe"]:
        clahe = cv2.createCLAHE(clipLimit=c["clahe_clip"],
                                tileGridSize=(c["clahe_tile"], c["clahe_tile"]))
        gri = clahe.apply(gri)
        adimlar["5 CLAHE"] = gri

    return (gri, adimlar) if return_steps else gri


def preprocess_mask(mask, cfg=None):
    """Maskeyi görüntüyle aynı şekilde küçültür (en yakın komşu) ve ikili yapar.

    Dönen değer: uint8, 0 = arka plan, 1 = hasar. Kural: mask > 0.
    """
    c = {**DEFAULT_CONFIG, **(cfg or {})}
    m = resize_max_side(mask, c["max_side"], cv2.INTER_NEAREST)
    return (m > 0).astype(np.uint8)