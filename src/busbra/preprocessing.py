import numpy as np


def get_mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """İkili (binary) lezyon segmentasyon maskesinden lezyonun en dış sınır
    koordinatlarını (bounding box) çıkarır.

    Parametreler:
        mask: (Height, Width) boyutunda 2D NumPy matrisi. 
              Arka plan 0, lezyon pikselleri > 0 olarak kabul edilir.

    Döndürür:
        (ymin, ymax, xmin, xmax) şeklinde tamsayı demeti (tuple).
        Python dilimleme (slicing) standardına uygun olarak ymax ve xmax 
        değerleri üst sınıra +1 eklenmiş (exclusive) haldedir.

    Hatalar:
        TypeError: mask nesnesi numpy.ndarray tipinde değilse.
        ValueError: mask 2 boyutlu değilse veya hiç pozitif piksel içermiyorsa.
    """
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a numpy.ndarray")
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-dimensional (H, W), got {mask.ndim} dimensions")

    y_indices, x_indices = np.where(mask > 0)
    if len(y_indices) == 0:
        raise ValueError("Mask contains no lesion pixels (all zeros)")

    ymin = int(y_indices.min())
    ymax = int(y_indices.max()) + 1
    xmin = int(x_indices.min())
    xmax = int(x_indices.max()) + 1

    return (ymin, ymax, xmin, xmax)


def crop_roi(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Verilen sınırlayıcı kutu (bbox) koordinatlarını kullanarak 2D görüntüden 
    lezyon ilgi alanını (ROI) kesip bağımsız bir kopya olarak döndürür.

    Parametreler:
        image: (Height, Width) boyutlu gri tonlamalı 2D NumPy matrisi.
        bbox: (ymin, ymax, xmin, xmax) tamsayı koordinatları.

    Döndürür:
        (roi_height, roi_width) boyutunda kırpılmış 2D NumPy matrisi.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image must be a 2-dimensional numpy.ndarray")

    ymin, ymax, xmin, xmax = bbox

    if ymin >= ymax or xmin >= xmax:
        raise ValueError(f"Invalid bbox coordinates: ymin={ymin}, ymax={ymax}, xmin={xmin}, xmax={xmax}")

    h, w = image.shape
    if ymin < 0 or xmin < 0 or ymax > h or xmax > w:
        raise ValueError(f"bbox out of image bounds (H={h}, W={w}): {bbox}")

    return image[ymin:ymax, xmin:xmax].copy()

from PIL import Image


def resize_and_pad(
    image: np.ndarray, target_size: tuple[int, int] = (128, 128)
) -> np.ndarray:
    """En-boy oranını koruyarak 2D görüntüyü yeniden boyutlandırır ve 
    hedef boyutun merkezine yerleştirip kenarları sıfırla (siyah) doldurur.

    Parametreler:
        image: (Height, Width) boyutunda 2D NumPy matrisi.
        target_size: (target_height, target_width) hedef piksel boyutları.

    Döndürür:
        (target_height, target_width) boyutunda ortalanmış 2D NumPy matrisi.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image must be a 2-dimensional numpy.ndarray")

    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size dimensions must be positive, got {target_size}")

    h, w = image.shape
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pil_img = Image.fromarray(image)
    resized_pil = pil_img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    resized_arr = np.array(resized_pil)

    padded = np.zeros((target_h, target_w), dtype=image.dtype)

    pad_y = (target_h - new_h) // 2
    pad_x = (target_w - new_w) // 2

    padded[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized_arr

    return padded

def normalize_image(image: np.ndarray) -> np.ndarray:
    """Piksel değerlerini [0, 255] aralığından [0.0, 1.0] aralığına ölçekler 
    ve veri tipini float32 olarak döndürür.

    Parametreler:
        image: 2D NumPy matrisi (genellikle uint8 tipinde).

    Döndürür:
        [0.0, 1.0] aralığında piksel değerlerine sahip 2D float32 NumPy matrisi.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image must be a 2-dimensional numpy.ndarray")

    return (image.astype(np.float32)) / 255.0

def preprocess_lesion(
    image: np.ndarray, mask: np.ndarray, target_size: tuple[int, int] = (128, 128)
) -> np.ndarray:
    """Ham ultrason görüntüsü ve ikili maskeden CNN_Lesion modeli için 
    kırpılmış, merkeze yerleştirilmiş ve normalize edilmiş 2D tensör üretir.

    Parametreler:
        image: (Height, Width) boyutunda ham ultrason görüntüsü.
        mask: (Height, Width) boyutunda uzman segmentasyon maskesi.
        target_size: Hedef kare boyut (varsayılan: (128, 128)).

    Döndürür:
        target_size boyutunda, [0.0, 1.0] aralığında float32 NumPy matrisi.
    """
    bbox = get_mask_bbox(mask)
    roi = crop_roi(image, bbox)
    padded = resize_and_pad(roi, target_size=target_size)
    return normalize_image(padded)

def preprocess_full_image(
    image: np.ndarray, target_size: tuple[int, int] = (128, 128)
) -> np.ndarray:
    """Tam ultrason görüntüsünden (maske kullanmadan) CNN_Full modeli için 
    merkeze yerleştirilmiş ve normalize edilmiş 2D tensör üretir.

    Parametreler:
        image: (Height, Width) boyutunda ham tam ultrason görüntüsü.
        target_size: Hedef kare boyut (varsayılan: (128, 128)).

    Döndürür:
        target_size boyutunda, [0.0, 1.0] aralığında float32 NumPy matrisi.
    """
    padded = resize_and_pad(image, target_size=target_size)
    return normalize_image(padded)

