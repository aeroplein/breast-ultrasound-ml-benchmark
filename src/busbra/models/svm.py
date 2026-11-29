from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.busbra.evaluation import calculate_metrics

FEATURE_COLUMNS = [
    "area", "perimeter", "circularity", "aspect_ratio",
    "mean_intensity", "std_intensity", "contrast",
    "dissimilarity", "homogeneity", "energy", "correlation",
]

def train_evaluate_svm_cv(
    features_df: pd.DataFrame,
    regul_cost: float = 1.0,
    kernel: str = "rbf",
    random_state: int = 42,
    output_oof_path: str | Path | None = None,
):
    df = features_df.copy()
    X = df[FEATURE_COLUMNS].values
    y = (df["Pathology"] == "malignant").astype(int).values
    folds = df["fold"].values

    oof_preds = np.zeros(len(df), dtype=int)
    oof_probs = np.zeros(len(df), dtype=float)
    fold_metrics_list = []

    unique_folds = sorted(np.unique(folds))
    for fold in unique_folds:
        train_mask = (folds != fold)
        test_mask = (folds == fold)

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = SVC(
            C=regul_cost,
            kernel=kernel,
            probability=True,
            random_state=random_state,
        )
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        y_prob = clf.predict_proba(X_test_scaled)[:, 1]
        oof_preds[test_mask] = y_pred
        oof_probs[test_mask] = y_prob
        metrics = calculate_metrics(y_test, y_pred, y_prob)
        metrics["fold"] = int(fold)
        fold_metrics_list.append(metrics)

    fold_metrics_df = pd.DataFrame(fold_metrics_list)
    summary_metrics = {}
    for metric_name in ["accuracy", "sensitivity", "specificity", "precision", "f1_score", "roc_auc"]:
        summary_metrics[f"{metric_name}_mean"] = float(fold_metrics_df[metric_name].mean())
        summary_metrics[f"{metric_name}_std"] = float(fold_metrics_df[metric_name].std())

    oof_df = pd.DataFrame({
        "ID": df["ID"],
        "Case": df["Case"],
        "Pathology": df["Pathology"],
        "fold": df["fold"],
        "y_true": y,
        "y_pred": oof_preds,
        "y_prob": oof_probs,
    })

    if output_oof_path is not None:
        out_path = Path(output_oof_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        oof_df.to_csv(out_path, index=False)

    return summary_metrics, fold_metrics_df, oof_df