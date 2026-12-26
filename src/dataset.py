"""
Rakam veri seti modülü.

Bilgisayardaki yazı tipleriyle 1-9 rakamlarını çizer, fotoğraftaki bozulmaları
taklit eder ve her örneği normalize_digit'ten geçirerek kaydeder.

Kullanım (ana klasörden):
    python -m src.dataset
"""

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.cells import normalize_digit

# Parametreler
SAMPLES_PER_DIGIT = 1000                 # Her rakam için üretilecek örnek sayısı
MAX_ANGLE = 6                            # En fazla döndürme (derece)
STRETCH = (0.85, 1.10)                   # Genişlik oranı (dar / geniş yazı tipleri)
DIGIT_HEIGHT = (20, 30)                  # Hücredeki rakam boyu (piksel)
NOISE_STD = 25                           # Gürültü şiddeti
THRESHOLD = (100, 156)                   # Eşik aralığı; rakamın kalınlığını değiştirir
CUT_PROBABILITY = 0.15                   # Üstü kırpılmış örnek oranı (kıvrık sayfa)
MIN_MAIN_PART = 0.90                     # En büyük parça beyaz alanın en az bu kadarı olmalı
SEED = 0                                 # Her çalıştırmada aynı veri üretilsin

OUT_PATH = "data/digits/digits.npz"
PREVIEW_PATH = "data/digits/onizleme.png"
STEPS_PATH = "data/digits/bozma_adimlari.png"
SAMPLES_DIR = "data/digits/ornekler"

FONT_DIRS = ["C:/Windows/Fonts", "/usr/share/fonts", "/System/Library/Fonts", "/Library/Fonts"]
# Kitap ve gazetelerde görülen sade yazı tipleri (dosya adları)
FONT_NAMES = {
    # Windows
    "arial", "arialbd", "ariblk", "calibri", "calibrib", "cambriab", "times", "timesbd",
    "verdana", "verdanab", "tahoma", "tahomabd", "segoeui", "segoeuib", "trebuc", "trebucbd",
    "georgia", "georgiab", "consola", "consolab", "cour", "courbd", "framd", "micross",
    # Linux / macOS
    "dejavusans", "dejavusans-bold", "dejavuserif", "dejavuserif-bold", "dejavusansmono",
    "liberationsans-regular", "liberationsans-bold", "liberationserif-regular",
    "liberationserif-bold", "liberationmono-regular", "helvetica",
}


def find_fonts():
    """FONT_NAMES listesindeki yazı tiplerinden bilgisayarda bulunanların yollarını döndürür."""
    found = {}
    for folder in FONT_DIRS:
        for root, _, files in os.walk(folder):
            for file in files:
                name, ext = os.path.splitext(file.lower())
                if ext in (".ttf", ".otf") and name in FONT_NAMES:
                    found.setdefault(name, os.path.join(root, file))
    if not found:
        raise FileNotFoundError("Uygun yazı tipi bulunamadı.")
    return [found[name] for name in sorted(found)]


def draw_digit(digit, font):
    """Rakamı siyah zemine beyaz ve büyük olarak çizer."""
    img = Image.new("L", (160, 160), 0)
    ImageDraw.Draw(img).text((80, 80), str(digit), fill=255, font=font, anchor="mm")
    return np.array(img)


def distort(img, rng, steps=None):
    """
    Temiz rakamı, fotoğraftan kesilmiş bir rakama benzetir.

    Args:
        img (np.ndarray): draw_digit çıktısı.
        rng (np.random.Generator): Rastgele sayı üreteci.
        steps (list): Verilirse ara görüntüler bu listeye eklenir (gösterim için).

    Returns:
        np.ndarray: Bozulmuş ikili rakam görüntüsü; örnek kullanılamazsa None.
    """
    # Hafif eğik çekim
    M = cv2.getRotationMatrix2D((80, 80), rng.uniform(-MAX_ANGLE, MAX_ANGLE), 1.0)
    rotated = cv2.warpAffine(img, M, (160, 160))

    # Hücredeki gerçek boyuta küçültme
    ys, xs = np.nonzero(rotated > 127)
    img = rotated[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height = int(rng.integers(DIGIT_HEIGHT[0], DIGIT_HEIGHT[1] + 1))
    width = max(3, round(img.shape[1] * height / img.shape[0] * rng.uniform(*STRETCH)))
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    small = cv2.copyMakeBorder(img, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)

    # Bulanıklık ve gürültü, ardından ikili görüntüye dönüş
    blurred = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.3, 0.9))
    noisy = blurred + rng.normal(0, NOISE_STD, blurred.shape)
    binary = (noisy > rng.integers(*THRESHOLD)).astype(np.uint8) * 255
    if steps is not None:
        steps += [rotated, small, blurred, np.clip(noisy, 0, 255).astype(np.uint8), binary]

    # Asıl programdaki gibi yalnızca en büyük parça alınır
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if len(stats) < 2:
        return None
    best = 1 + np.argmax(stats[1:, 4])
    x, y, w, h, area = stats[best]
    if area < MIN_MAIN_PART * stats[1:, 4].sum():
        return None  # Rakam ikiye bölünmüş; yarım örnek modeli yanıltır
    digit = (labels == best).astype(np.uint8)[y:y + h, x:x + w] * 255

    # Kıvrık sayfada olduğu gibi üst kısmın kesilmesi
    if rng.random() < CUT_PROBABILITY:
        digit = digit[int(rng.integers(1, 5)):]
    return digit


def make_dataset(fonts, samples=SAMPLES_PER_DIGIT, seed=SEED):
    """
    Veri setini üretir.

    Returns:
        tuple:
            - np.ndarray: (N, 28, 28) boyutlu rakam görüntüleri.
            - np.ndarray: Etiketler (1-9).
            - np.ndarray: Her örneğin yazı tipi numarası.
    """
    rng = np.random.default_rng(seed)
    loaded = [ImageFont.truetype(path, 110) for path in fonts]
    images, labels, font_ids = [], [], []

    for digit in range(1, 10):
        clean = [draw_digit(digit, font) for font in loaded]
        count = 0
        while count < samples:
            font_id = count % len(loaded)  # Her yazı tipi eşit sayıda kullanılır
            sample = distort(clean[font_id], rng)
            if sample is None or not sample.any():
                continue
            images.append(normalize_digit(sample))
            labels.append(digit)
            font_ids.append(font_id)
            count += 1

    return np.array(images), np.array(labels), np.array(font_ids)


def save_preview(images, labels, path, cols=20, seed=SEED):
    """Her rakamdan rastgele cols örneği bir satıra dizerek kaydeder."""
    rng = np.random.default_rng(seed)
    rows = []
    for digit in range(1, 10):
        chosen = rng.choice(np.flatnonzero(labels == digit), cols, replace=False)
        tiles = [cv2.copyMakeBorder(images[i], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=110) for i in chosen]
        rows.append(np.hstack(tiles))
    sheet = np.vstack(rows)
    cv2.imwrite(path, cv2.resize(sheet, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


def save_steps(font_path, path, digit=7, seed=3):
    """Tek bir rakamın temiz hâlinden 28x28 örneğe kadar geçtiği adımları yan yana kaydeder."""
    clean = draw_digit(digit, ImageFont.truetype(font_path, 110))
    steps = [clean]
    sample = distort(clean, np.random.default_rng(seed), steps)
    steps.append(normalize_digit(sample))

    names = ["1 temiz", "2 dondurme", "3 kucultme", "4 bulaniklik", "5 gurultu", "6 esikleme", "7 sonuc 28x28"]
    tiles = []
    for name, img in zip(names, steps):
        scale = 200 / max(img.shape)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        tile = np.full((240, 210), 235, np.uint8)
        y0, x0 = 35 + (200 - img.shape[0]) // 2, (210 - img.shape[1]) // 2
        tile[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        cv2.putText(tile, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(path, np.hstack(tiles))


def save_samples(images, labels, font_ids, fonts, out_dir):
    """Her rakam ve yazı tipi için bir örneği ayrı PNG olarak kaydeder (ornekler/7/arial.png)."""
    for digit in range(1, 10):
        folder = os.path.join(out_dir, str(digit))
        os.makedirs(folder, exist_ok=True)
        for font_id, font in enumerate(fonts):
            i = np.flatnonzero((labels == digit) & (font_ids == font_id))[0]
            name = os.path.splitext(os.path.basename(font))[0].lower()
            big = cv2.resize(images[i], None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(folder, f"{name}.png"), big)


def main():
    fonts = find_fonts()
    print(f"{len(fonts)} yazı tipi bulundu: " + ", ".join(os.path.basename(f) for f in fonts))

    images, labels, font_ids = make_dataset(fonts)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.savez_compressed(OUT_PATH, images=images, labels=labels, font_ids=font_ids)
    save_preview(images, labels, PREVIEW_PATH)
    print(f"{len(images)} örnek üretildi -> {OUT_PATH}")
    print(f"Önizleme -> {PREVIEW_PATH}")

    save_steps(fonts[0], STEPS_PATH)
    save_samples(images, labels, font_ids, fonts, SAMPLES_DIR)
    print(f"Bozma adımları -> {STEPS_PATH}")
    print(f"Tek tek örnekler -> {SAMPLES_DIR}")


if __name__ == "__main__":
    main()