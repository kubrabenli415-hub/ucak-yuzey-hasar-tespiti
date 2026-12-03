"""Sentetik hasar ekleme (defect injection).

Hasarsız bir yüzey görüntüsüne çatlak, boya kabarması ve korozyon ekler;
her üretimde hasar maskesini de üretir.

Maske sınıf kodları: 0 arka plan, 1 çatlak, 2 boya kabarması, 3 korozyon.
Tüm boyutlar görüntünün en uzun kenarına göre ölçeklenir, böylece aynı kod
256x256 yamalarda da büyük uçak fotoğraflarında da çalışır.

Kullanım:
    out, label = inject(img_bgr, [CORROSION, CRACK], np.random.default_rng(1))
"""
import cv2
import numpy as np

CRACK, BLISTER, CORROSION = 1, 2, 3
CLASS_NAMES = {CRACK: "catlak", BLISTER: "kabarma", CORROSION: "korozyon"}

# Tüm ayarlar burada. Başka yerde sabit sayı yok.
CFG = {
    "ref_size": 256,                  # çatlak kalınlığının tanımlandığı referans boyut (piksel)
    # çatlak
    "crack_len": (0.45, 0.90),        # toplam uzunluk / en uzun kenar
    "crack_width": (1.0, 3.0),        # referans boyutta kalınlık (piksel)
    "crack_darkness": (0.50, 0.80),
    "crack_branch_prob": 0.6,
    # boya kabarması
    "blister_count": (3, 10),
    "blister_radius": (0.015, 0.05),  # yarıçap / en uzun kenar
    "blister_cluster": 0.15,          # kümelenme yayılımı / en uzun kenar
    "blister_height": 0.22,           # kabarma yüksekliği / yarıçap (düşük = yassı kubbe)
    # korozyon
    "corr_size": (0.06, 0.14),        # leke ölçeği / en uzun kenar
    "corr_alpha": (0.55, 0.85),
}


# ------------------------------------------------------------------ yardımcılar
def _noise(h, w, rng, cell):
    """Düşük frekanslı pürüzsüz gürültü."""
    gh, gw = max(2, int(h / cell) + 2), max(2, int(w / cell) + 2)
    n = rng.random((gh, gw)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return n


def _norm01(a):
    return (a - a.min()) / (np.ptp(a) + 1e-6)


# ------------------------------------------------------------------ çatlak
def crack_mask(h, w, rng, cfg=CFG):
    L = max(h, w)
    s = L / cfg["ref_size"]
    mask = np.zeros((h, w), np.uint8)
    total = rng.uniform(*cfg["crack_len"]) * L
    step = max(2.0, 0.012 * L)
    x0 = rng.uniform(0.15 * w, 0.85 * w)
    y0 = rng.uniform(0.15 * h, 0.85 * h)
    angle0 = rng.uniform(0, 2 * np.pi)
    width0 = rng.uniform(*cfg["crack_width"]) * s

    def walk(x, y, angle, length, width):
        pts = [(x, y)]
        d = 0.0
        while d < length:
            angle += rng.normal(0, 0.28)
            x += step * np.cos(angle)
            y += step * np.sin(angle)
            pts.append((x, y))
            d += step
            if not (0 <= x < w and 0 <= y < h):
                break
        n = len(pts)
        for i in range(n - 1):
            t = i / max(1, n - 1)
            wd = max(1, int(round(width * (1 - 0.6 * t))))
            p1 = (int(pts[i][0]), int(pts[i][1]))
            p2 = (int(pts[i + 1][0]), int(pts[i + 1][1]))
            cv2.line(mask, p1, p2, 1, wd, cv2.LINE_8)
        return pts

    main = walk(x0, y0, angle0, total / 2, width0) + walk(x0, y0, angle0 + np.pi, total / 2, width0)
    if rng.random() < cfg["crack_branch_prob"] and len(main) > 6:
        for _ in range(int(rng.integers(1, 3))):
            bx, by = main[int(rng.integers(2, len(main) - 2))]
            side = rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
            walk(bx, by, angle0 + side, total * rng.uniform(0.15, 0.35), max(1.0, width0 * 0.6))
    return mask


def apply_crack(img, mask, rng, cfg=CFG):
    s = max(img.shape[:2]) / cfg["ref_size"]
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.6 * s + 0.3)
    a = np.clip(a * 1.4, 0, 1)
    halo = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0 * s)
    halo = np.clip(halo * 1.5, 0, 1)
    dark = rng.uniform(*cfg["crack_darkness"])
    out = img.astype(np.float32)
    out *= (1 - 0.18 * halo)[..., None]   # çevresinde hafif gölge
    out *= (1 - dark * a)[..., None]      # çatlak çizgisi
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ korozyon
def corrosion_mask(h, w, rng, cfg=CFG):
    """(maske, doku alanı) döndürür."""
    L = max(h, w)
    sigma = rng.uniform(*cfg["corr_size"]) * L
    cx = rng.uniform(0.2 * w, 0.8 * w)
    cy = rng.uniform(0.2 * h, 0.8 * h)
    ang = rng.uniform(0, np.pi)
    ar = rng.uniform(1.0, 2.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    u = (dx * np.cos(ang) + dy * np.sin(ang)) / (sigma * ar)
    v = (-dx * np.sin(ang) + dy * np.cos(ang)) / sigma
    env = np.exp(-(u * u + v * v) / 2)
    noise = _norm01(0.6 * _noise(h, w, rng, L / 10) + 0.3 * _noise(h, w, rng, L / 30)
                    + 0.1 * _noise(h, w, rng, L / 80))
    field = env * (0.45 + 1.1 * noise)
    m = (field > rng.uniform(0.42, 0.58)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = max(3, int(0.012 * L) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 0.0005 * h * w:
            out[lab == i] = 1
    return out, noise


def apply_corrosion(img, mask, field, rng, cfg=CFG):
    h, w = img.shape[:2]
    L = max(h, w)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.01 * L + 0.8)
    soft = np.clip(soft * 1.2, 0, 1)
    # ince ölçekli gürültü: leke içinde düzensiz saydamlık ve ton değişimi
    fine = _norm01(_noise(h, w, rng, max(2.0, L / 60)))
    t = np.clip(0.55 * field + 0.45 * fine, 0, 1)[..., None]
    dark = np.array([18, 40, 85], np.float32)       # BGR: koyu kahverengi
    light = np.array([45, 120, 195], np.float32)    # BGR: turuncu pas
    rust = dark * (1 - t) + light * t
    speck = cv2.GaussianBlur(rng.normal(0, 16, (h, w)).astype(np.float32), (0, 0), 0.6)[..., None]
    rust = np.clip(rust + speck, 0, 255)
    lum = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
    lum = (0.7 + 0.6 * lum)[..., None]               # alttaki yüzey dokusu hafifçe görünür
    alpha = soft * rng.uniform(*cfg["corr_alpha"]) * (0.65 + 0.35 * fine)
    # çukurcuklar: lekenin içinde küçük koyu noktalar
    pits = (fine < 0.18).astype(np.float32) * (soft > 0.6)
    alpha = np.clip(alpha + 0.25 * cv2.GaussianBlur(pits, (0, 0), 0.7), 0, 1)[..., None]
    out = img.astype(np.float32) * (1 - alpha) + rust * lum * alpha
    halo = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.03 * L + 1) * 0.30, 0, 0.14)[..., None]
    out = out * (1 - halo) + ((dark + light) / 2) * halo   # çevreye yayılan pas lekesi
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ boya kabarması
def blister_height(h, w, rng, cfg=CFG):
    L = max(h, w)
    n = int(rng.integers(cfg["blister_count"][0], cfg["blister_count"][1] + 1))
    cx0 = rng.uniform(0.2 * w, 0.8 * w)
    cy0 = rng.uniform(0.2 * h, 0.8 * h)
    spread = cfg["blister_cluster"] * L
    H = np.zeros((h, w), np.float32)
    for _ in range(n):
        cx = float(np.clip(rng.normal(cx0, spread), 0, w - 1))
        cy = float(np.clip(rng.normal(cy0, spread), 0, h - 1))
        r = rng.uniform(*cfg["blister_radius"]) * L
        r = max(r, 2.5)
        ar = rng.uniform(0.7, 1.3)
        ang = rng.uniform(0, np.pi)
        ext = int(2.2 * r * max(1.0, ar)) + 2
        x1, x2 = max(0, int(cx) - ext), min(w, int(cx) + ext)
        y1, y2 = max(0, int(cy) - ext), min(h, int(cy) + ext)
        if x2 <= x1 or y2 <= y1:
            continue
        yy, xx = np.mgrid[y1:y2, x1:x2].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        u = (dx * np.cos(ang) + dy * np.sin(ang)) / (r * ar)
        v = (-dx * np.sin(ang) + dy * np.cos(ang)) / r
        bump = np.sqrt(np.clip(1 - (u * u + v * v), 0, 1)) * r * cfg["blister_height"]
        H[y1:y2, x1:x2] = np.maximum(H[y1:y2, x1:x2], bump)
    return H


def apply_blister(img, H, rng, cfg=CFG):
    Hs = cv2.GaussianBlur(H, (0, 0), 0.8)
    gx = cv2.Sobel(Hs, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(Hs, cv2.CV_32F, 0, 1, ksize=3) / 8
    light = np.array([-0.55, -0.55, 0.63], np.float32)       # ışık sol üstten
    light /= np.linalg.norm(light)
    nz = 1 / np.sqrt(gx * gx + gy * gy + 1)
    shade = (-gx * nz) * light[0] + (-gy * nz) * light[1] + nz * light[2] - light[2]
    shade = np.clip(shade * 1.3, -0.35, 0.35)
    spec = np.clip(shade - 0.18, 0, None) * 70                 # hafif parlama
    inside = np.clip(cv2.GaussianBlur((H > 0.15).astype(np.float32), (0, 0), 1.0), 0, 1)
    out = img.astype(np.float32) * (1 + shade[..., None]) + spec[..., None] + 4 * inside[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ ana işlev
def inject(img, kinds, rng, cfg=CFG):
    """img: BGR (ya da gri) uint8. kinds: CRACK/BLISTER/CORROSION listesi.

    Döndürür: (hasarlı BGR görüntü, sınıf kodlu maske). Listedeki sıra önemlidir:
    sonra gelen hasar, çakışan piksellerde maskeyi ezer.
    """
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    out = img.copy()
    label = np.zeros((h, w), np.uint8)
    for kind in kinds:
        if kind == CRACK:
            m = crack_mask(h, w, rng, cfg)
            out = apply_crack(out, m, rng, cfg)
        elif kind == BLISTER:
            H = blister_height(h, w, rng, cfg)
            m = (H > 0.15).astype(np.uint8)
            out = apply_blister(out, H, rng, cfg)
        elif kind == CORROSION:
            m, field = corrosion_mask(h, w, rng, cfg)
            out = apply_corrosion(out, m, field, rng, cfg)
        else:
            raise ValueError(f"Bilinmeyen hasar türü: {kind}")
        label[m > 0] = kind
    return out, label