"""
Ön işleme modülü.

Girdi görüntüsünü standart boyuta ölçekler ve ızgara tespitine uygun
ikili (binary) görüntüye dönüştürür. Çıktıda ızgara çizgileri ve rakamlar
beyaz (255), arka plan siyah (0) olarak temsil edilir.
"""

import cv2
import numpy as np

# Parametreler
TARGET_WIDTH = 900          # Ölçekleme sonrası görüntü genişliği (piksel)
BLUR_KERNEL = (9, 9)        # Gaussian bulanıklaştırma çekirdek boyutu
THRESH_BLOCK_SIZE = 21      # Adaptif eşikleme komşuluk penceresi (tek sayı)
THRESH_C = 7                # Adaptif eşikleme sabiti


def load_image(path):
    """
    Görüntüyü yoldan okur.

    """
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {path}")
    return image


def preprocess(image):
    """
    Görüntüyü ızgara tespiti için ön işler.

    İşlem adımları:
        1. Ölçekleme: Parametrelerin farklı çözünürlüklerde tutarlı
           davranması için genişlik TARGET_WIDTH değerine sabitlenir.
        2. Gri tona dönüştürme.
        3. Gaussian bulanıklaştırma: Yüksek frekanslı gürültüyü azaltır.
        4. Adaptif eşikleme: Yerel komşuluğa göre eşik belirlendiğinden
           düzensiz aydınlatmaya karşı dayanıklıdır. Sabit (C) değeri,
           kâğıt dokusu kaynaklı zayıf kontrastlı bölgeleri bastırır.
        5. Dilatasyon: Izgara çizgilerindeki kopuklukları kapatarak dış
           çerçevenin kapalı bir kontur oluşturmasını sağlar.

    Args:
        image (np.ndarray): BGR formatında girdi görüntüsü.

    Returns:
        dict: Ara adım görüntüleri.
            - "resized": Ölçeklenmiş BGR görüntü.
            - "gray":    Gri ton görüntü.
            - "blurred": Bulanıklaştırılmış görüntü.
            - "thresh":  İkili görüntü (ön plan beyaz).
            - "dilated": Genişletilmiş ikili görüntü.
    """
    # 1. Ölçekleme
    scale = TARGET_WIDTH / image.shape[1]
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # 2. Gri ton
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 3. Gaussian bulanıklaştırma
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)

    # 4. Adaptif eşikleme (THRESH_BINARY_INV: koyu ön plan beyaza çevrilir,
    #    çünkü cv2.findContours beyaz nesneleri arar)
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        THRESH_BLOCK_SIZE,
        THRESH_C,
    )

    # 5. Dilatasyon (3x3 çapraz yapılandırma elemanı)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    dilated = cv2.dilate(thresh, kernel)

    return {
        "resized": resized,
        "gray": gray,
        "blurred": blurred,
        "thresh": thresh,
        "dilated": dilated,
    }