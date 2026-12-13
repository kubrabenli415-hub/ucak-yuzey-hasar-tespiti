"""Crack500 üzerinde eğitilmiş U-Net (ResNet34) ile çatlak maskesi tahmini.

Ağırlıklar: models/unet_crack500_best.pt (Kaggle'da eğitildi, git'te yok).
Girdi renkli (BGR) görüntü; ön işleme yok, yalnızca ImageNet normalizasyonu.
"""
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parents[1]
AGIRLIK = ROOT / "models" / "unet_crack500_best.pt"
ORT = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ESIK = 0.5   # eğitimde seçilen sabit değer; test üzerinde ayarlanmaz

_cihaz = "cuda" if torch.cuda.is_available() else "cpu"
_model = None


def yukle():
    global _model
    if _model is None:
        m = smp.Unet("resnet34", encoder_weights=None, classes=1)
        m.load_state_dict(torch.load(AGIRLIK, map_location="cpu"))
        _model = m.to(_cihaz).eval()
    return _model


@torch.no_grad()
def olasilik(bgr):
    """Her piksel için çatlak olasılığı (float32, görüntüyle aynı boyut)."""
    model = yukle()
    h, w = bgr.shape[:2]
    x = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - ORT) / STD
    ph, pw = (-h) % 32, (-w) % 32          # U-Net 32'nin katı boyut ister
    if ph or pw:
        x = cv2.copyMakeBorder(x, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(_cihaz)
    p = torch.sigmoid(model(t))[0, 0].cpu().numpy()
    return p[:h, :w]


def tahmin(bgr, esik=ESIK):
    """0/255 uint8 çatlak maskesi."""
    return ((olasilik(bgr) >= esik) * 255).astype(np.uint8)