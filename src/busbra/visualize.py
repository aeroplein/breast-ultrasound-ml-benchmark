from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import auc, confusion_matrix, roc_curve


def plot_roc_curves(
    oof_dict: dict,
    output_path: str | Path | None = None,
):
    fig, ax = plt.subplots(figsize=(8, 6))
    pastel_colors = ["#F48FB1", "#4DD0E1", "#CE93D8", "#A5D6A7"]

    for idx, (model_name, oof_df) in enumerate(oof_dict.items()):
        false_positive_rate, true_positive_rate, _ = roc_curve(
            oof_df["y_true"], oof_df["y_prob"]
        )
        roc_auc = auc(false_positive_rate, true_positive_rate)
        color = pastel_colors[idx % len(pastel_colors)]
        ax.plot(
            false_positive_rate,
            true_positive_rate,
            color=color,
            linewidth=2.5,
            label=f"{model_name} (AUC = {roc_auc:.4f})",
        )

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Chance (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Out-of-Fold ROC Curves Comparison")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

    plt.tight_layout()
    plt.show()


def plot_confusion_matrices(
    oof_dict: dict,
    output_path: str | Path | None = None,
):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    axes_flat = axes.ravel()
    class_labels = ["Benign", "Malignant"]

    for ax, (model_name, oof_df) in zip(axes_flat, oof_dict.items()):
        matrix = confusion_matrix(oof_df["y_true"], oof_df["y_pred"], labels=[0, 1])
        heatmap = ax.imshow(matrix, cmap="RdPu", alpha=0.75)

        for row_idx in range(2):
            for col_idx in range(2):
                value = matrix[row_idx, col_idx]
                ax.text(
                    col_idx,
                    row_idx,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if heatmap.norm(value) > 0.75 else "#222222",
                )

        ax.set_title(model_name, fontsize=11)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_labels)
        ax.set_yticklabels(class_labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

    plt.show()