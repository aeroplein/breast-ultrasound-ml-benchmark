import io
import math
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion
from skimage.feature import graycomatrix, graycoprops

from src.busbra.preprocessing import crop_roi, get_mask_bbox


def extract_shape_features(mask: np.ndarray) -> dict[str, float]:
    """İkili segmentasyon maskesinden lezyonun geometrik ve morfolojik 
    şekil özniteliklerini hesaplar.

    Parametreler:
        mask: (Height, Width) boyutunda ikili lezyon segmentasyon maskesi.

    Döndürür:
        'area', 'perimeter', 'circularity', 'aspect_ratio' özniteliklerini 
        içeren sözlük.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("mask must be a 2-dimensional numpy.ndarray")

    binary_mask = mask > 0
    area = float(np.count_nonzero(binary_mask))

    if area == 0:
        raise ValueError("Mask contains no lesion pixels (area is zero)")

    eroded = binary_erosion(binary_mask)
    boundary = binary_mask & (~eroded)
    perimeter = float(np.count_nonzero(boundary))

    if perimeter > 0:
        circularity = float((4.0 * math.pi * area) / (perimeter ** 2))
    else:
        circularity = 0.0

    ymin, ymax, xmin, xmax = get_mask_bbox(mask)
    h_box = ymax - ymin
    w_box = xmax - xmin
    aspect_ratio = float(w_box / h_box)

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
    }

def extract_intensity_features(
    image: np.ndarray, 
    mask: np.ndarray
) -> dict[str, float]:
    """Hesaplanan ikili maske altındaki lezyon piksellerinin birinci derece 
    yoğunluk istatistiklerini (ortalama ve standart sapma) çıkarır.

    Parametreler:
        image: (Height, Width) boyutunda gri seviye ultrason görüntüsü.
        mask: (Height, Width) boyutunda ikili lezyon segmentasyon maskesi.

    Döndürür:
        'mean_intensity' ve 'std_intensity' özniteliklerini içeren sözlük.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image must be a 2-dimensional numpy.ndarray")
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("mask must be a 2-dimensional numpy.ndarray")
    if image.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch: image shape {image.shape} != mask shape {mask.shape}"
        )

    binary_mask = mask > 0
    if not np.any(binary_mask):
        raise ValueError("Mask contains no lesion pixels")

    lesion_pixels = image[binary_mask]

    mean_intensity = float(np.mean(lesion_pixels))
    std_intensity = float(np.std(lesion_pixels))

    return {
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
    }

def extract_glcm_features(
    image: np.ndarray, 
    mask: np.ndarray
) -> dict[str, float]:
    """Lezyonun sınırlayıcı kutu (ROI) bölgesinden gri seviye eş-oluşum 
    matrisi (GLCM) tabanlı Haralick doku özniteliklerini çıkarır.

    Parametreler:
        image: (Height, Width) boyutunda uint8 gri seviye ultrason görüntüsü.
        mask: (Height, Width) boyutunda ikili lezyon segmentasyon maskesi.

    Döndürür:
        'contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation'
        özniteliklerini içeren sözlük.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image must be a 2-dimensional numpy.ndarray")
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("mask must be a 2-dimensional numpy.ndarray")
    if image.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch: image shape {image.shape} != mask shape {mask.shape}"
        )

    bbox = get_mask_bbox(mask)
    roi = crop_roi(image, bbox)

    angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    glcm = graycomatrix(
        roi,
        distances=[1],
        angles=angles,
        levels=256,
        symmetric=True,
        normed=True,
    )

    contrast = float(np.mean(graycoprops(glcm, "contrast")))
    dissimilarity = float(np.mean(graycoprops(glcm, "dissimilarity")))
    homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    energy = float(np.mean(graycoprops(glcm, "energy")))
    correlation = float(np.mean(graycoprops(glcm, "correlation")))

    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "energy": energy,
        "correlation": correlation,
    }

def extract_all_features(
    image: np.ndarray, 
    mask: np.ndarray
) -> dict[str, float]:
    """Bir lezyon görüntüsü ve maskesinden tüm şekil, birinci derece yoğunluk 
    ve GLCM doku özniteliklerini çıkararak birleştirilmiş bir sözlük döndürür.

    Parametreler:
        image: (Height, Width) boyutunda uint8 gri seviye ultrason görüntüsü.
        mask: (Height, Width) boyutunda ikili lezyon segmentasyon maskesi.

    Döndürür:
        11 adet sayısal özniteliği içeren sözlük.
    """
    features = {}
    features.update(extract_shape_features(mask))
    features.update(extract_intensity_features(image, mask))
    features.update(extract_glcm_features(image, mask))
    return features

def extract_dataset_features(
    zip_path: str | Path,
    split_csv_path: str | Path,
    output_csv_path: str | Path | None = None,
) -> pd.DataFrame:
    """Veri kümesindeki tüm ultrason görüntüleri ve maskeleri için 
    11 özniteliği çıkarır, bölme meta verileriyle birleştirir ve kaydeder.

    Parametreler:
        zip_path: Ham BUSBRA zip dosyasının yolu.
        split_csv_path: 5-fold bölme manifestosunun yolu (5_fold_case_split.csv).
        output_csv_path: Sonuç tablosunun kaydedileceği CSV yolu (opsiyonel).

    Döndürür:
        1875 satır ve 15 sütundan oluşan pandas.DataFrame.
    """
    split_df = pd.read_csv(split_csv_path)
    records = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        for _, row in split_df.iterrows():
            img_id = str(row["ID"])
            mask_id = img_id.replace("bus_", "mask_")

            img_bytes = archive.read(f"BUSBRA/Images/{img_id}.png")
            mask_bytes = archive.read(f"BUSBRA/Masks/{mask_id}.png")

            with Image.open(io.BytesIO(img_bytes)) as img:
                img_arr = np.array(img)
            with Image.open(io.BytesIO(mask_bytes)) as mask:
                mask_arr = np.array(mask)

            feats = extract_all_features(img_arr, mask_arr)

            record = {
                "ID": img_id,
                "Case": row["Case"],
                "Pathology": row["Pathology"],
                "fold": row["fold"],
            }
            record.update(feats)
            records.append(record)

    features_df = pd.DataFrame(records)

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_csv(out_path, index=False)

    return features_df