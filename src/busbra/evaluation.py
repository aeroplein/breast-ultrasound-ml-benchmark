import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


def calculate_metrics(
    y_true: np.ndarray | list,
    y_pred: np.ndarray | list,
    y_prob: np.ndarray | list | None = None,
) -> dict[str, float]:
    """İkili sınıflandırma sonuçları için tanısal ve genel performans metriklerini hesaplar.

    Parametreler:
        y_true: Gerçek ikili etiketler (0 veya 1).
        y_pred: Tahmin edilen ikili etiketler (0 veya 1).
        y_prob: Pozitif sınıfa (1) ait tahmin olasılıkları (opsiyonel).

    Döndürür:
        accuracy, sensitivity, specificity, precision, f1_score ve roc_auc
        değerlerini içeren sözlük.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}"
        )

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    total = tn + fp + fn + tp
    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    if (precision + sensitivity) > 0:
        f1_score = float(2.0 * (precision * sensitivity) / (precision + sensitivity))
    else:
        f1_score = 0.0

    if y_prob is not None:
        y_prob = np.asarray(y_prob).ravel()
        if len(np.unique(y_true)) > 1:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        else:
            roc_auc = 0.5
    else:
        roc_auc = 0.5

    return {
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1_score": f1_score,
        "roc_auc": roc_auc,
    }