"""
Izgara tespiti ve perspektif düzeltme modülü.

İkili görüntüde sudoku ızgarasının dış çerçevesini tespit eder, köşe
noktalarını belirler ve ızgarayı kare biçimli bir görüntüye dönüştürür.
"""

import cv2
import numpy as np

# Parametreler
MIN_AREA_RATIO = 0.10                          # Izgaranın kaplaması gereken asgari görüntü oranı
MAX_CANDIDATES = 5                             # İncelenecek en büyük kontur sayısı
EPSILON_RATIOS = (0.02, 0.03, 0.04, 0.05, 0.06)  # Çokgen yaklaşımı tolerans değerleri
WARP_SIZE = 450                                # Düzeltilmiş ızgara boyutu (9'un katı; hücre = 50 px)


def find_grid_contour(binary):
    """
    İkili görüntüde sudoku ızgarasının dört köşesini tespit eder.

    Yöntem:
        1. Dış konturlar bulunur ve alana göre azalan sırada sıralanır.
        2. Asgari alan koşulunu sağlayan her aday için dışbükey örtü
           (convex hull) hesaplanır. Bu işlem, kenara bitişik gürültüden ve
           sayfa kıvrımından kaynaklanan girintileri giderir.
        3. Örtü, artan tolerans değerleriyle çokgene yaklaştırılır
           (Douglas-Peucker). Dört köşeli ilk sonuç ızgara olarak kabul edilir.

    Args:
        binary (np.ndarray): İkili görüntü (ön plan beyaz).

    Returns:
        tuple:
            - np.ndarray: (4, 2) boyutlu köşe koordinatları (sırasız).
            - np.ndarray: Izgaranın kontur noktaları (findContours).
            - np.ndarray: Dışbükey örtü noktaları (convexHull).

    Raises:
        ValueError: Uygun dörtgen bulunamazsa.
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Görüntüde kontur bulunamadı.")

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    min_area = MIN_AREA_RATIO * binary.shape[0] * binary.shape[1]

    for contour in contours[:MAX_CANDIDATES]:
        if cv2.contourArea(contour) < min_area:
            break  # Liste sıralı olduğundan kalan adaylar daha küçüktür

        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)

        for ratio in EPSILON_RATIOS:
            approx = cv2.approxPolyDP(hull, ratio * perimeter, True)
            if len(approx) == 4:
                return approx.reshape(4, 2), contour, hull

    raise ValueError("Sudoku ızgarası tespit edilemedi.")


def order_corners(pts):
    """
    Köşe noktalarını saat yönünde sıralar: sol-üst, sağ-üst, sağ-alt, sol-alt.

    Görüntü koordinat sisteminde (x sağa, y aşağı artar):
        - x + y toplamı sol-üst köşede en küçük, sağ-alt köşede en büyüktür.
        - y - x farkı sağ-üst köşede en küçük, sol-alt köşede en büyüktür.

    Args:
        pts (np.ndarray): (4, 2) boyutlu köşe koordinatları.

    Returns:
        np.ndarray: (4, 2) boyutlu, float32 tipinde sıralı köşeler.
    """
    pts = pts.astype("float32")
    ordered = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # Sol-üst
    ordered[2] = pts[np.argmax(s)]  # Sağ-alt

    d = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(d)]  # Sağ-üst
    ordered[3] = pts[np.argmax(d)]  # Sol-alt

    return ordered


def warp_grid(image, corners, size=WARP_SIZE):
    """
    Perspektif dönüşümü ile ızgarayı kare görüntüye dönüştürür.

    Not: Dönüşüm düzlemsel (homografi) olduğundan perspektif bozulmasını
    giderir; sayfa kıvrımı gibi düzlemsel olmayan bozulmaları gidermez.

    Args:
        image (np.ndarray): Kaynak görüntü (gri veya BGR).
        corners (np.ndarray): order_corners ile sıralanmış (4, 2) köşeler.
        size (int): Çıktı görüntüsünün kenar uzunluğu (piksel).

    Returns:
        tuple:
            - np.ndarray: (size, size) boyutlu düzeltilmiş görüntü.
            - np.ndarray: 3x3 dönüşüm matrisi. Sonucu kaynak görüntüye geri
              yansıtmak için ters dönüşümde kullanılır.
    """
    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1],
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(image, M, (size, size))
    return warped, M


def draw_points(binary, points, color, radius):
    """
    Noktaları ve aralarındaki çizgileri ikili görüntü üzerine çizer.

    Args:
        binary (np.ndarray): İkili görüntü; çizim öne çıksın diye karartılır.
        points (np.ndarray): Kontur biçiminde noktalar.
        color (tuple): BGR renk.
        radius (int): Nokta yarıçapı (piksel).

    Returns:
        np.ndarray: Çizim yapılmış BGR görüntü.
    """
    vis = cv2.cvtColor(binary // 3, cv2.COLOR_GRAY2BGR)
    cv2.polylines(vis, [points], isClosed=True, color=color, thickness=1)
    for x, y in points.reshape(-1, 2):
        cv2.circle(vis, (int(x), int(y)), radius, color, -1)
    return vis


def draw_corners(image, corners):
    """
    Tespit edilen çerçeveyi ve köşe indekslerini görüntü üzerine çizer.

    Args:
        image (np.ndarray): BGR görüntü.
        corners (np.ndarray): Sıralanmış (4, 2) köşeler.

    Returns:
        np.ndarray: Çizim yapılmış görüntü kopyası.
    """
    vis = image.copy()
    pts = corners.astype(int)
    center = pts.mean(axis=0)

    cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=3)

    for i, (x, y) in enumerate(pts):
        cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)
        # Etiketi görüntü sınırları içinde tutmak için merkeze doğru kaydır
        tx = int(x + (20 if center[0] > x else -30))
        ty = int(y + (30 if center[1] > y else -15))
        cv2.putText(vis, str(i), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    return vis