"""
Sudoku çözücü - ana program.

İşlem hattı (pipeline):
    1. Ön işleme          (src/preprocess.py)
    2. Izgara tespiti     (src/grid.py)
    3. Perspektif düzeltme (src/grid.py)
    4. Çizgi ayırma       (src/cells.py)
    5. Rakam tespiti      (src/cells.py)
    6. Rakam tanıma       (src/predict.py)
    7. Sudoku çözme       (src/solver.py)
    8. Sonucu gösterme    (src/overlay.py)

Kullanım:
    python main.py                  # IMAGES listesindeki tüm görüntüleri işler
    python main.py <görüntü_yolu>   # Belirtilen görüntüleri işler

Çıktılar (outputs/ dizini):
    <n>_cikti.png        Görüntünün tüm ara adımlarını içeren özet figür
    <görüntü_adı>/       Her ara adımın ayrı kaydı
"""

import glob
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")  # Etkileşimsiz arka uç: figürler yalnızca dosyaya yazılır
import matplotlib.pyplot as plt

from src.preprocess import load_image, preprocess
from src.grid import find_grid_contour, order_corners, warp_grid, draw_corners, draw_points
from src.cells import remove_grid_lines, extract_digits, draw_cells, digit_strip, normalize_steps
from src.predict import MIN_CONFIDENCE, load_model, read_digits, print_grid, draw_reading
from src.solver import find_conflicts, solve
from src.overlay import draw_solution

IMAGES = [
    "data/test_images/sudoku1.png",
    "data/test_images/sudoku2.png",
    "data/test_images/sudoku3.webp",
]
OUT_DIR = "outputs"
FIGURE_COLS = 4
LINE_STEPS = ("warped_thresh", "horizontal", "vertical", "merged", "lines", "digits")
DIGIT_STEPS = ("digits", "parts", "digits_clean")


def count_gray(img):
    """İkili olması gereken görüntüde 0 ve 255 dışındaki piksel sayısını döndürür."""
    return int(((img > 0) & (img < 255)).sum())


def process_image(path, model):
    """
    Tek bir görüntü üzerinde işlem hattını çalıştırır.

    Args:
        path (str): Görüntü dosyasının yolu.
        model (DigitCNN): Eğitilmiş rakam tanıma modeli.

    Returns:
        tuple:
            - dict: Adım adına göre ara çıktı görüntüleri.
            - dict: normalize_digit aşamalarının görüntüleri.
    """
    image = load_image(path)

    # Ön işleme
    steps = preprocess(image)
    image = steps.pop("resized")  # Sonraki adımlar ölçeklenmiş görüntü üzerinde çalışır

    # Izgara tespiti
    points, contour, hull = find_grid_contour(steps["dilated"])
    corners = order_corners(points)
    print(f"  Nokta sayısı: kontur {len(contour)} -> convex hull {len(hull)} -> köşe {len(corners)}")
    steps["contour"] = draw_points(steps["dilated"], contour, (255, 170, 40), 2)
    steps["hull"] = draw_points(steps["dilated"], hull, (60, 230, 60), 5)
    steps["corners"] = draw_corners(image, corners)

    # Perspektif düzeltme
    # Renkli çıktı sonucun görselleştirilmesinde, ikili çıktı hücre analizinde kullanılır.
    warped_color, M = warp_grid(image, corners)
    warped_raw, _ = warp_grid(steps["thresh"], corners)
    # warpPerspective doğrusal interpolasyon yaptığı için kenarlarda ara gri
    # değerler oluşur; görüntü yeniden ikili hale getirilir.
    _, warped_thresh = cv2.threshold(warped_raw, 127, 255, cv2.THRESH_BINARY)
    print(f"  Gri piksel: temizlemeden önce {count_gray(warped_raw)}, sonra {count_gray(warped_thresh)}")
    steps["warped"] = warped_color
    steps["warped_raw"] = warped_raw
    steps["warped_thresh"] = warped_thresh

    # Izgara çizgilerini ayırma (morfolojik açma)
    lines, digits, parts = remove_grid_lines(warped_thresh)
    steps.update(parts)  # horizontal, vertical, merged
    steps["lines"] = lines
    steps["digits"] = digits

    # Rakam tespiti: bileşenler süzülür ve hücrelere atanır
    cell_digits, boxes, parts = extract_digits(digits)
    steps.update(parts)  # parts, digits_clean
    steps["cells"] = draw_cells(warped_color, boxes)
    steps["digit_strip"] = digit_strip(cell_digits)

    # Rakamı 28x28'e getirme aşamaları (rapor için ayrı figür)
    norm = normalize_steps(steps["digits_clean"], boxes)

    count = sum(d is not None for row in cell_digits for d in row)
    print(f"  Dolu hücre sayısı: {count}")

    # Rakam tanıma: her dolu hücredeki rakam modele sorulur
    grid, confidence = read_digits(model, cell_digits)
    steps["reading"] = draw_reading(warped_color, grid, confidence)
    print_grid(grid)
    for r in range(9):
        for c in range(9):
            if grid[r][c] and confidence[r][c] < MIN_CONFIDENCE:
                print(f"  Emin değil: {r + 1}. satır {c + 1}. sütun -> {grid[r][c]} (%{confidence[r][c] * 100:.0f})")

    # Çözme: önce okunan rakamlar kurallara uyuyor mu diye bakılır
    solved = [row[:] for row in grid]   # Okunan tablo bozulmasın diye kopya
    conflicts = find_conflicts(grid)
    if conflicts:
        cells = ", ".join(f"{r + 1}. satır {c + 1}. sütun" for r, c in conflicts)
        print(f"  ÇÖZÜLEMEDİ: çakışan rakamlar var -> {cells}")
    elif not solve(solved):
        print("  ÇÖZÜLEMEDİ: bu rakamlarla çözüm yok, bir rakam yanlış okunmuş olabilir")
    else:
        print("  Çözüm:")
        print_grid(solved)
        steps["solution"] = draw_solution(image, grid, solved, M)

    return steps, norm


def save_figure(steps, path, title, cols=FIGURE_COLS):
    """
    Ara adımları tek bir figürde ızgara düzeninde birleştirip kaydeder.

    Args:
        steps (dict): Adım adına göre görüntüler.
        path (str): Çıktı dosyasının yolu.
        title (str): Figür başlığı.
        cols (int): Figürdeki sütun sayısı.
    """
    rows = -(-len(steps) // cols)  # Tavan bölmesi
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.ravel()

    for ax in axes:
        ax.axis("off")

    for ax, (name, img) in zip(axes, steps.items()):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # OpenCV BGR -> matplotlib RGB
        else:
            ax.imshow(img, cmap="gray")
        ax.set_title(name)

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  Kaydedildi: {path}")


def save_steps(steps, out_dir):
    """
    Her ara adımı ayrı PNG dosyası olarak kaydeder.

    Args:
        steps (dict): Adım adına göre görüntüler.
        out_dir (str): Çıktı dizini.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Önceki çalıştırmadan kalan adım görsellerini sil (01_..., 02_... biçimindekiler)
    for old in glob.glob(os.path.join(out_dir, "[0-9][0-9]_*.png")):
        os.remove(old)

    for i, (name, img) in enumerate(steps.items(), start=1):
        cv2.imwrite(os.path.join(out_dir, f"{i:02d}_{name}.png"), img)


def main():
    images = sys.argv[1:] or IMAGES
    os.makedirs(OUT_DIR, exist_ok=True)
    model = load_model()

    for i, path in enumerate(images, start=1):
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"[{i}/{len(images)}] {path}")

        # Hatalı bir görüntü diğerlerinin işlenmesini engellemez
        try:
            steps, norm = process_image(path, model)
        except (FileNotFoundError, ValueError) as e:
            print(f"  HATA: {e}")
            continue

        save_figure(steps, os.path.join(OUT_DIR, f"{i}_cikti.png"), title=name)
        save_steps(steps, os.path.join(OUT_DIR, name))
        if "solution" in steps:
            cv2.imwrite(os.path.join(OUT_DIR, f"{name}_cozum.png"), steps["solution"])
        # Çizgi silme aşamaları tek figürde (rapor için)
        save_figure({k: steps[k] for k in LINE_STEPS},
                    os.path.join(OUT_DIR, name, "cizgi_silme.png"),
                    title="Izgara çizgilerinin silinmesi", cols=3)
        # Lekelerin elenmesi: önce, seçim, sonra
        save_figure({k: steps[k] for k in DIGIT_STEPS},
                    os.path.join(OUT_DIR, name, "rakam_secimi.png"),
                    title="Rakamların lekelerden ayrılması", cols=3)
        if norm:
            save_figure(norm, os.path.join(OUT_DIR, name, "normalize.png"),
                        title="Rakamın 28x28'e getirilmesi", cols=3)


if __name__ == "__main__":
    main()