"""
Rakam tanıma modülü.

Eğitilmiş modeli yükler ve hücrelerdeki rakamları okur.
"""

import cv2
import torch

from src.cells import CELL_SIZE
from src.model import DigitCNN

MODEL_PATH = "models/digit_cnn.pt"
MIN_CONFIDENCE = 0.90   # Bunun altındaki tahminler "emin değil" sayılır


def load_model(path=MODEL_PATH):
    """Kaydedilmiş modeli yükler ve tahmine hazırlar."""
    model = DigitCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def read_digits(model, cell_digits):
    """
    Hücrelerdeki rakam görüntülerini okur.

    Args:
        model (DigitCNN): Eğitilmiş model.
        cell_digits (list): extract_digits'in döndürdüğü 9x9 rakam görüntüleri.

    Returns:
        tuple:
            - list: 9x9 sudoku tablosu; boş hücreler 0.
            - list: 9x9 güven değerleri (0-1); boş hücreler None.
    """
    grid = [[0] * 9 for _ in range(9)]
    confidence = [[None] * 9 for _ in range(9)]

    for row in range(9):
        for col in range(9):
            image = cell_digits[row][col]
            if image is None:
                continue
            x = torch.tensor(image, dtype=torch.float32).view(1, 1, 28, 28) / 255
            probs = torch.softmax(model(x), dim=1)[0]   # 9 puan -> 9 olasılık
            best = int(probs.argmax())
            grid[row][col] = best + 1                   # 0-8 -> 1-9
            confidence[row][col] = float(probs[best])
    return grid, confidence


def print_grid(grid):
    """Sudoku tablosunu terminale yazar; boş hücreler nokta ile gösterilir."""
    for r, row in enumerate(grid):
        if r in (3, 6):
            print("  ------+-------+------")
        cells = [str(v) if v else "." for v in row]
        print("  " + " | ".join(" ".join(cells[i:i + 3]) for i in (0, 3, 6)))


def draw_reading(warped_color, grid, confidence):
    """Okunan rakamları hücrelerin sağ altına yazar: yeşil emin, kırmızı emin değil."""
    vis = cv2.resize(warped_color, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    size = CELL_SIZE * 2
    for r in range(9):
        for c in range(9):
            if grid[r][c]:
                color = (0, 160, 0) if confidence[r][c] >= MIN_CONFIDENCE else (0, 0, 255)
                org = (c * size + size - 30, r * size + size - 10)
                cv2.putText(vis, str(grid[r][c]), org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)
    return vis