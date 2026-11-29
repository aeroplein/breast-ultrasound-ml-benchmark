from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.busbra.evaluation import calculate_metrics

FEATURE_COLUMNS = [
    "area",
    "perimeter",
    "circularity",
    "aspect_ratio",
    "mean_intensity",
    "std_intensity",
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
]


def train_evaluate_decision_tree_cv(
    features_df: pd.DataFrame,
    max_depth: int | None = 5,
    random_state: int = 42,
    output_oof_path: str | Path | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame, pd.Series]:
    """5-katlı çapraz doğrulama ile Karar Ağacı modelini eğitir ve değerlendirir.

    Parametreler:
        features_df: 11 öznitelik ve 'fold', 'Pathology' sütunlarını içeren DataFrame.
        max_depth: Ağaç derinlik sınırı.
        random_state: Tekrarlanabilirlik tohumu.
        output_oof_path: Out-of-fold tahminlerinin kaydedileceği CSV yolu (opsiyonel).

    Döndürür:
        (summary_metrics, fold_metrics_df, oof_predictions_df, mean_feature_importances)
    """
    df = features_df.copy()
    X = df[FEATURE_COLUMNS].values
    y = (df["Pathology"] == "malignant").astype(int).values
    folds = df["fold"].values

    oof_preds = np.zeros(len(df), dtype=int)
    oof_probs = np.zeros(len(df), dtype=float)
    fold_metrics_list = []
    models = []

    unique_folds = sorted(np.unique(folds))
    for fold in unique_folds:
        train_mask = (folds != fold)
        test_mask = (folds == fold)

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        clf = DecisionTreeClassifier(
            max_depth=max_depth,
            random_state=random_state,
        )
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        oof_preds[test_mask] = y_pred
        oof_probs[test_mask] = y_prob

        metrics = calculate_metrics(y_test, y_pred, y_prob)
        metrics["fold"] = int(fold)
        fold_metrics_list.append(metrics)
        models.append(clf)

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

    importances_matrix = np.array([clf.feature_importances_ for clf in models])
    mean_importances = pd.Series(
        importances_matrix.mean(axis=0),
        index=FEATURE_COLUMNS,
    ).sort_values(ascending=False)

    return summary_metrics, fold_metrics_df, oof_df, mean_importances