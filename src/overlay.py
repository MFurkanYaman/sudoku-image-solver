"""
Sonuç gösterimi modülü.

Bulunan rakamları, ters perspektif dönüşümüyle orijinal fotoğrafa yazar.
"""

import cv2
import numpy as np

from src.grid import WARP_SIZE

# Parametreler
SCALE = 3                    # Yazılar net çıksın diye 3 kat büyük çizilir
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SIZE = 2.8              # Rakam, hücrenin yarısına yakın yükseklikte olur
THICKNESS = 7
COLOR = (200, 60, 0)         # Mavi (OpenCV sırası: mavi, yeşil, kırmızı)


def draw_solution(image, grid, solved, M):
    """
    Çözümde bulunan rakamları fotoğraftaki boş hücrelere yazar.

    Args:
        image (np.ndarray): Fotoğraf (BGR).
        grid (list): Okunan tablo; boş hücreler 0.
        solved (list): Çözülmüş tablo.
        M (np.ndarray): warp_grid'in döndürdüğü dönüşüm matrisi.

    Returns:
        np.ndarray: Çözümün yazıldığı fotoğraf.
    """
    # 1. Rakamları düz (kare) sudokuda, boş bir katmana yaz
    size = WARP_SIZE * SCALE
    cell = size // 9
    layer = np.zeros((size, size), np.uint8)
    for row in range(9):
        for col in range(9):
            if grid[row][col] == 0:                      # Yalnızca boş hücreler
                text = str(solved[row][col])
                (w, h), _ = cv2.getTextSize(text, FONT, FONT_SIZE, THICKNESS)
                x = col * cell + (cell - w) // 2
                y = row * cell + (cell + h) // 2
                cv2.putText(layer, text, (x, y), FONT, FONT_SIZE, 255, THICKNESS, cv2.LINE_AA)

    # 2. Katmanı ters dönüşümle fotoğraftaki yerine oturt
    enlarge = np.diag([SCALE, SCALE, 1.0])
    height, width = image.shape[:2]
    mask = cv2.warpPerspective(layer, np.linalg.inv(enlarge @ M), (width, height), flags=cv2.INTER_AREA)

    # 3. Rakamların olduğu yerleri boya
    alpha = mask[:, :, None] / 255
    return (image * (1 - alpha) + np.array(COLOR) * alpha).astype(np.uint8)