"""
Hücre analizi modülü.

Düzeltilmiş ikili ızgara görüntüsünden ızgara çizgilerini ayırır,
rakamları tespit edip hücrelere atar ve model girdisi olarak normalize eder.
"""

import cv2
import numpy as np

from src.grid import WARP_SIZE

# Parametreler
CELL_SIZE = WARP_SIZE // 9          # Hücre boyutu (50 px)
LINE_LENGTH = int(CELL_SIZE * 1.2)  # Çizgi kabul edilecek asgari uzunluk (60 px)
LINE_DILATE = 3                     # Çizgi maskesinin genişletme çekirdeği
CURVE_TOLERANCE = 7                 # Kıvrık çizgiler için dik yönde kalınlaştırma (px)
GAP_TOLERANCE = 5                   # Kesik çizgilerdeki boşlukları kapatmak için çizgi yönünde genişletme (px)

# Rakam süzgeci (hücre boyutuna oranla)
MIN_AREA_RATIO = 0.02     # Asgari alan: CELL_SIZE^2 * oran (gürültü noktalarını eler)
MIN_HEIGHT_RATIO = 0.30   # Asgari yükseklik (yatay çizgi artıklarını eler)
MAX_HEIGHT_RATIO = 0.90   # Azami yükseklik (dikey çizgi artıklarını eler)
MAX_WIDTH_RATIO = 0.80    # Azami genişlik (yatay çizgi artıklarını eler)
MAX_OFFSET_RATIO = 0.35   # Merkezin hücre merkezinden azami uzaklığı

DIGIT_SIZE = 28           # Model girdisi boyutu
DIGIT_BOX = 20            # Rakamın 28x28 içinde sığdırılacağı kutu (MNIST ile aynı düzen)


def remove_grid_lines(warped_thresh):
    """
    Morfolojik açma ile ızgara çizgilerini ayırır ve görüntüden siler.

    Yöntem:
        Açma (erosion + dilation), yapılandırma elemanının sığmadığı
        yapıları siler. LINE_LENGTH x 1 boyutlu yatay eleman yalnızca bu
        uzunluktan uzun yatay yapıları, yani yatay ızgara çizgilerini
        korur. Rakamlar bir hücreden küçük olduğundan silinir. Aynı işlem
        dikey eleman ile dikey çizgiler için tekrarlanır.

        LINE_LENGTH, hücre boyundan (50 px) uzun seçilmiştir: bir hücreye
        sığan rakam bu uzunluğa ulaşamaz, birkaç hücre boyunca devam eden
        ızgara çizgisi ise ulaşır. Geride kalan kısa çizgi parçaları
        is_digit süzgecinde elenir.

        Sayfa kıvrımı olan görüntülerde çizgiler düz değildir; 1 piksel
        yüksekliğindeki eleman kıvrık çizgi üzerinde LINE_LENGTH boyunca kalamaz
        ve çizgi parçalı olarak geride kalır. Bu nedenle açmadan önce görüntü
        çizgiye dik yönde CURVE_TOLERANCE kadar genişletilir: kıvrık çizgi
        düz bir banda dönüşür ve açma işleminden sağ çıkar. Rakamların
        yatay/dikey parçaları genişletme sonrasında da LINE_LENGTH'ten kısa
        kaldığı için silinmeye devam eder.

    Args:
        warped_thresh (np.ndarray): Düzeltilmiş ikili görüntü (ön plan beyaz).

    Returns:
        tuple:
            - np.ndarray: Çizgi maskesi (çizgiler beyaz).
            - np.ndarray: Çizgileri silinmiş görüntü (yalnızca rakamlar).
            - dict: Ara görüntüler ("horizontal", "vertical", "merged").
    """
    # Yatay çizgiler: önce dikey yönde kalınlaştırılır, böylece kıvrık bir
    # çizgi yatay elemanın sığabileceği düz bir banda dönüşür.
    thick_h = cv2.dilate(warped_thresh, np.ones((CURVE_TOLERANCE, GAP_TOLERANCE), np.uint8))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_LENGTH, 1))
    horizontal = cv2.morphologyEx(thick_h, cv2.MORPH_OPEN, h_kernel)

    # Dikey çizgiler: aynı işlem yatay kalınlaştırma ile
    thick_v = cv2.dilate(warped_thresh, np.ones((GAP_TOLERANCE, CURVE_TOLERANCE), np.uint8))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, LINE_LENGTH))
    vertical = cv2.morphologyEx(thick_v, cv2.MORPH_OPEN, v_kernel)

    # Yatay ve dikey çizgiler tek görüntüde birleştirilir
    merged = cv2.bitwise_or(horizontal, vertical)

    # Çizgi maskesi; kenarlardaki ince artıkları da kapsaması için genişletilir
    lines = cv2.dilate(merged, np.ones((LINE_DILATE, LINE_DILATE), np.uint8))

    # Maskenin tersi ile AND: çizgi pikselleri silinir, rakamlar kalır
    digits = cv2.bitwise_and(warped_thresh, cv2.bitwise_not(lines))

    parts = {"horizontal": horizontal, "vertical": vertical, "merged": merged}
    return lines, digits, parts


def is_digit(w, h, area, cx, cy):
    """
    Bir bağlı bileşenin rakam olup olmadığına boyut ve konumuna göre karar verir.

    Args:
        w, h (int): Sınırlayıcı kutunun genişliği ve yüksekliği.
        area (int): Bileşenin piksel sayısı.
        cx, cy (float): Bileşenin ağırlık merkezi.

    Returns:
        bool: Bileşen rakam kabul edilirse True.
    """
    if area < MIN_AREA_RATIO * CELL_SIZE ** 2:
        return False
    if not (MIN_HEIGHT_RATIO * CELL_SIZE <= h <= MAX_HEIGHT_RATIO * CELL_SIZE):
        return False
    if w > MAX_WIDTH_RATIO * CELL_SIZE:
        return False

    # Ağırlık merkezinin bulunduğu hücrenin merkezine uzaklık
    col, row = int(cx // CELL_SIZE), int(cy // CELL_SIZE)
    dx = abs(cx - (col + 0.5) * CELL_SIZE)
    dy = abs(cy - (row + 0.5) * CELL_SIZE)
    return max(dx, dy) <= MAX_OFFSET_RATIO * CELL_SIZE


def normalize_digit(mask):
    """
    Rakam maskesini model girdisine dönüştürür.

    Rakam, en-boy oranı korunarak DIGIT_BOX x DIGIT_BOX kutuya sığdırılır ve
    DIGIT_SIZE x DIGIT_SIZE görüntünün ortasına yerleştirilir. Böylece
    rakamın görüntüdeki boyutu ve konumu modele etki etmez.
    Not: Eğitim verisi de aynı fonksiyondan geçirilecektir.

    Args:
        mask (np.ndarray): Yalnızca rakamı içeren ikili görüntü parçası.

    Returns:
        np.ndarray: (DIGIT_SIZE, DIGIT_SIZE) boyutlu uint8 görüntü.
    """
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = crop.shape
    scale = DIGIT_BOX / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    out = np.zeros((DIGIT_SIZE, DIGIT_SIZE), np.uint8)
    y0, x0 = (DIGIT_SIZE - new_h) // 2, (DIGIT_SIZE - new_w) // 2
    out[y0:y0 + new_h, x0:x0 + new_w] = crop
    return out


def normalize_steps(digits_clean, boxes):
    """
    normalize_digit aşamalarını en geniş ve en dar rakam üzerinde gösterir.

    Args:
        digits_clean (np.ndarray): Yalnızca rakamları içeren ikili görüntü.
        boxes (list): extract_digits'in döndürdüğü 9x9 kutu listesi.

    Returns:
        dict: Başlık -> görüntü; her rakam için kırpılmış, boyutlandırılmış
              ve ortalanmış hâl. Boyutlar karşılaştırılabilsin diye hepsi
              aynı büyüklükte gri zemine yerleştirilir.
    """
    filled = sorted((box for row in boxes for box in row if box), key=lambda box: box[2])
    if not filled:
        return {}

    steps = {}
    for no, (x, y, w, h) in enumerate((filled[-1], filled[0]), start=1):
        crop = digits_clean[y:y + h, x:x + w]
        out = normalize_digit(crop)
        ys, xs = np.nonzero(out)
        small = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        for label, img in (("kırpılmış", crop), ("boyutlandırılmış", small), ("ortalanmış", out)):
            ih, iw = img.shape
            canvas = np.full((CELL_SIZE, CELL_SIZE), 110, np.uint8)
            y0, x0 = (CELL_SIZE - ih) // 2, (CELL_SIZE - iw) // 2
            canvas[y0:y0 + ih, x0:x0 + iw] = img
            steps[f"Örnek {no}: {label} ({iw}x{ih})"] = canvas
    return steps


def extract_digits(digits_mask):
    """
    Rakamları tespit edip ait oldukları hücrelere yerleştirir.

    Yöntem:
        Hücreleri tek tek kesmek yerine bağlı bileşen analizi tüm görüntüde
        yapılır ve her bileşen, ağırlık merkezinin düştüğü hücreye atanır.
        Böylece sayfa kıvrımı nedeniyle hücre sınırına taşan rakamlar
        kesilmez. Bileşenler is_digit süzgecinden geçirilir; aynı hücreye
        birden fazla aday düşerse en büyüğü seçilir.

    Args:
        digits_mask (np.ndarray): Çizgileri silinmiş ikili görüntü.

    Returns:
        tuple:
            - list: 9x9 liste; dolu hücrede (28, 28) rakam görüntüsü, boşta None.
            - list: 9x9 liste; dolu hücrede (x, y, w, h) kutusu, boşta None.
            - dict: Ara görüntüler ("parts", "digits_clean").
    """
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(digits_mask, connectivity=8)

    digits = [[None] * 9 for _ in range(9)]
    boxes = [[None] * 9 for _ in range(9)]
    best_area = [[0] * 9 for _ in range(9)]
    best_id = [[0] * 9 for _ in range(9)]  # Hücreye seçilen parçanın numarası

    for i in range(1, n):  # 0 numaralı bileşen arka plandır
        x, y, w, h, area = stats[i]
        cx, cy = centroids[i]
        if not is_digit(w, h, area, cx, cy):
            continue

        row, col = int(cy // CELL_SIZE), int(cx // CELL_SIZE)
        if area > best_area[row][col]:
            best_area[row][col] = area
            best_id[row][col] = i
            component = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
            digits[row][col] = normalize_digit(component)
            boxes[row][col] = (x, y, w, h)

    accepted = [i for row in best_id for i in row if i]
    parts = {
        "parts": draw_parts(digits_mask, stats, accepted),
        "digits_clean": np.isin(labels, accepted).astype(np.uint8) * 255,
    }
    return digits, boxes, parts


def draw_parts(digits_mask, stats, accepted):
    """
    Tüm parçaları kutu içinde gösterir: rakamlar yeşil, elenenler kırmızı.

    Args:
        digits_mask (np.ndarray): Çizgileri silinmiş ikili görüntü.
        stats (np.ndarray): connectedComponentsWithStats ölçüleri.
        accepted (list): Rakam kabul edilen parçaların numaraları.

    Returns:
        np.ndarray: Kutuların net görünmesi için 2 kat büyütülmüş BGR görüntü.
    """
    vis = cv2.cvtColor(digits_mask, cv2.COLOR_GRAY2BGR)
    vis = cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for i in range(1, len(stats)):  # 0 numaralı bileşen arka plandır
        x, y, w, h = (int(v) * 2 for v in stats[i][:4])
        color = (60, 220, 60) if i in accepted else (60, 60, 255)
        cv2.rectangle(vis, (x - 4, y - 4), (x + w + 3, y + h + 3), color, 2)
    return vis


def draw_cells(warped_color, boxes):
    """
    Hücre sınırlarını ve tespit edilen rakam kutularını çizer.

    Args:
        warped_color (np.ndarray): Düzeltilmiş BGR görüntü.
        boxes (list): extract_digits'in döndürdüğü 9x9 kutu listesi.

    Returns:
        np.ndarray: Çizim yapılmış görüntü kopyası.
    """
    vis = warped_color.copy()
    for k in range(10):
        p = min(k * CELL_SIZE, WARP_SIZE - 1)
        cv2.line(vis, (p, 0), (p, WARP_SIZE - 1), (255, 150, 0), 1)
        cv2.line(vis, (0, p), (WARP_SIZE - 1, p), (255, 150, 0), 1)

    for row in boxes:
        for box in row:
            if box is not None:
                x, y, w, h = box
                cv2.rectangle(vis, (x - 2, y - 2), (x + w + 1, y + h + 1), (0, 200, 0), 2)
    return vis


def digit_strip(digits, cols=9):
    """
    Normalize edilmiş rakam görüntülerini satır satır bir şeritte birleştirir.

    Args:
        digits (list): extract_digits'in döndürdüğü 9x9 rakam listesi.
        cols (int): Şeritteki sütun sayısı.

    Returns:
        np.ndarray: Birleşik gri görüntü (rakam yoksa boş bir kare).
    """
    tiles = [d for row in digits for d in row if d is not None]
    if not tiles:
        return np.zeros((DIGIT_SIZE, DIGIT_SIZE), np.uint8)

    pad = 2
    tiles = [cv2.copyMakeBorder(t, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=128) for t in tiles]
    blank = np.full_like(tiles[0], 128)
    while len(tiles) % cols:
        tiles.append(blank)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)