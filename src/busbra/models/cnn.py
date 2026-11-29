import io
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.busbra.evaluation import calculate_metrics
from src.busbra.preprocessing import preprocess_full_image, preprocess_lesion

class SimpleUltrasoundCNN(nn.Module):
    def __init__(self, dropout_rate: float = 0.3):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.conv_block_3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=64, out_features=1),
        )
        



    def forward(self, image_batch: torch.Tensor) -> torch.Tensor:
        features = self.conv_block_1(image_batch)
        features = self.conv_block_2(features)
        features = self.conv_block_3(features)
        pooled = self.global_pool(features)
        logits = self.classifier(pooled)
        return logits.squeeze(dim=1)

def load_image_tensors(
    zip_path: str | Path,
    split_csv_path: str | Path,
    mode: str = "full",
    target_size: tuple[int, int] = (128, 128),
) -> tuple[np.ndarray, pd.DataFrame]:
    if mode not in ("full", "lesion"):
        raise ValueError(f"mode must be 'full' or 'lesion', got {mode!r}")

    split_df = pd.read_csv(split_csv_path)
    processed_images = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        for _, row in split_df.iterrows():
            image_id = str(row["ID"])
            image_bytes = archive.read(f"BUSBRA/Images/{image_id}.png")
            with Image.open(io.BytesIO(image_bytes)) as img:
                image_array = np.array(img)

            if mode == "lesion":
                mask_id = image_id.replace("bus_", "mask_")
                mask_bytes = archive.read(f"BUSBRA/Masks/{mask_id}.png")
                with Image.open(io.BytesIO(mask_bytes)) as mask_img:
                    mask_array = np.array(mask_img)
                processed = preprocess_lesion(image_array, mask_array, target_size=target_size)
            else:
                processed = preprocess_full_image(image_array, target_size=target_size)

            processed_images.append(processed)
    image_tensors = np.stack(processed_images, axis=0)[:, np.newaxis, :, :]
    return image_tensors, split_df

def train_evaluate_cnn_cv(
    zip_path: str | Path,
    split_csv_path: str | Path,
    mode: str = "full",
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    random_state: int = 42,
    output_oof_path: str | Path | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    images, split_df = load_image_tensors(zip_path, split_csv_path, mode=mode)
    y = (split_df["Pathology"] == "malignant").astype(int).values
    folds = split_df["fold"].values

    oof_preds = np.zeros(len(split_df), dtype=int)
    oof_probs = np.zeros(len(split_df), dtype=float)
    fold_metrics_list = []
    unique_folds = sorted(np.unique(folds))


    for fold in unique_folds:
        train_mask = (folds != fold)
        test_mask = (folds == fold)

        train_dataset = TensorDataset(
            torch.tensor(images[train_mask], dtype=torch.float32),
            torch.tensor(y[train_mask], dtype=torch.float32),
        )
        test_dataset = TensorDataset(
            torch.tensor(images[test_mask], dtype=torch.float32),
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        model = SimpleUltrasoundCNN().to(device)
        loss_fn = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        for _ in range(epochs):
            model.train()
            for batch_images, batch_labels in train_loader:
                batch_images = batch_images.to(device)
                batch_labels = batch_labels.to(device)

                optimizer.zero_grad()
                logits = model(batch_images)
                loss = loss_fn(logits, batch_labels)
                loss.backward()
                optimizer.step()

        model.eval()
        fold_probs_list = []
        with torch.no_grad():
            for (batch_images,) in test_loader:
                batch_images = batch_images.to(device)
                logits = model(batch_images)
                probs = torch.sigmoid(logits).cpu().numpy()
                fold_probs_list.append(probs)

        y_prob = np.concatenate(fold_probs_list)
        y_pred = (y_prob >= 0.5).astype(int)

        oof_preds[test_mask] = y_pred
        oof_probs[test_mask] = y_prob

        metrics = calculate_metrics(y[test_mask], y_pred, y_prob)
        metrics["fold"] = int(fold)
        fold_metrics_list.append(metrics)

    fold_metrics_df = pd.DataFrame(fold_metrics_list)

    summary_metrics = {}
    for metric_name in ["accuracy", "sensitivity", "specificity", "precision", "f1_score", "roc_auc"]:
        summary_metrics[f"{metric_name}_mean"] = float(fold_metrics_df[metric_name].mean())
        summary_metrics[f"{metric_name}_std"] = float(fold_metrics_df[metric_name].std())

    oof_df = pd.DataFrame({
        "ID": split_df["ID"],
        "Case": split_df["Case"],
        "Pathology": split_df["Pathology"],
        "fold": split_df["fold"],
        "y_true": y,
        "y_pred": oof_preds,
        "y_prob": oof_probs,
    })

    if output_oof_path is not None:
        out_path = Path(output_oof_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        oof_df.to_csv(out_path, index=False)

    return summary_metrics, fold_metrics_df, oof_df