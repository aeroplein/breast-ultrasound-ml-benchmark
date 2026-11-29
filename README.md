# Breast Ultrasound Lesion Classification on BUS-BRA: Classical ML and CNN Comparison

An end-to-end data mining study comparing classical machine learning models on handcrafted morphological and texture features against a convolutional neural network for binary breast ultrasound lesion classification (**benign vs. malignant**) on the public **BUS-BRA** dataset.

---

## 1. Project Purpose & Experimental Design

Comparing tabular feature-based classifiers with image-based deep learning on clinical ultrasound data requires controlling both **how patients are partitioned** and **what prior annotation each condition consumes**. This project was designed from the ground up around three methodological principles:

1. **Case-Grouped Cross-Validation (`Case`-Level Partitioning):**  
   In BUS-BRA, most clinical cases include two ultrasound views (`-l` and `-r`). Splitting randomly at the image level places views of the same lesion into both training and test sets. All models in this repository are evaluated on the exact same **5-fold stratified, case-grouped split** (`data/splits/5_fold_case_split.csv`), ensuring zero `Case` overlap between training and validation folds while preserving class proportions.
2. **Geometry-Preserving Image Standardization:**  
   Lesion width-to-height proportion is a primary morphological cue in breast ultrasound. Naive non-isotropic resizing to a square grid distorts lesion aspect ratio. For CNN inputs, images are resized along their longer side with bilinear interpolation and symmetrically zero-padded (`letterboxing`) to `128 × 128`, followed by `[0.0, 1.0]` Min-Max scaling.
3. **Controlled Four-Condition Main Comparison:**  
   Three model families are evaluated across four main experimental conditions on identical folds, explicitly distinguishing conditions that require an expert segmentation mask from full-image inference:
   - **Decision Tree (`max_depth = 5`):** Trained on 11 handcrafted shape, intensity, and GLCM texture features extracted using the expert lesion mask.
   - **RBF SVM (`C = 1.0`):** Trained on the same 11 numerical features, with `StandardScaler` fitted strictly inside each training fold.
   - **`CNN_Full` (20 epochs):** `SimpleUltrasoundCNN` trained directly on full ultrasound images (`128 × 128`), requiring **no** segmentation mask.
   - **`CNN_Lesion` (20 epochs):** The exact same `SimpleUltrasoundCNN` architecture and training schedule applied to images cropped to a tight bounding box derived from the expert mask (`128 × 128`).

---

## 2. Dataset & Quality Verification

- **Source:** Public **BUS-BRA** (Breast Ultrasound – Brazil) dataset (`data/raw/BUSBRA.zip`), collected at the National Institute of Cancer (INCa), Rio de Janeiro, Brazil.
- **Sample & Case Counts:** `1,875` grayscale B-mode ultrasound scans (`.png`) paired with `1,875` binary expert segmentation masks across `1,064` unique clinical cases (`811` two-image cases and `253` single-image cases).
- **Target Variable (`Pathology`):** Binary label encoded as `malignant = 1` (`607` images, `32.4%`) and `benign = 0` (`1,268` images, `67.6%`).
- **Verification & Data Integrity Checks:**
  - `bus_data.csv` and the extracted `1,875 × 15` tabular dataset (`data/features/features_tabular.csv`) contain **0 missing values**.
  - Automated cross-checking between CSV metadata and decoded PNG headers identified **4 `Height` metadata mismatches** (while all `Width` entries matched); actual decoded PNG dimensions were used throughout preprocessing and verification without modifying raw archive files.
  - Every binary mask was verified to be non-empty, dimensionally aligned with its paired ultrasound scan, and fully contained within image bounds.
- **Privacy & Scope:** All records are anonymized public scans identified solely by numeric IDs (e.g., `bus_0001-l`). This repository is strictly an academic data mining study and is not intended for clinical use.

---

## 3. Preprocessing & Feature Extraction Pipeline

### Image Preprocessing (`src/busbra/preprocessing.py`)
- `get_mask_bbox(mask)`: Computes tight `[ymin, ymax, xmin, xmax]` bounding-box coordinates from positive pixels (`mask > 0`).
- `crop_roi(image, bbox)`: Extracts an independent sub-image corresponding to the lesion bounding box with boundary validation.
- `resize_and_pad(image, target_size=(128, 128))`: Preserves aspect ratio via isotropic scaling and centered zero-padding.
- `normalize_image(image)`: Scales `uint8` pixel intensities `[0, 255]` to `float32` `[0.0, 1.0]`.

### Handcrafted Tabular Features (`src/busbra/features.py`)
Each scan is represented by 11 numerical features computed from the ultrasound image and its paired expert mask:
- **Morphological Shape Features (4):**
  - `area`: Lesion pixel count ($\text{count}(M > 0)$).
  - `perimeter`: Boundary pixel count derived via binary morphological erosion ($M \land \neg\,\text{erode}(M)$).
  - `circularity`: Compactness ratio ($4\pi \cdot \text{Area} / \text{Perimeter}^2$).
  - `aspect_ratio`: Bounding-box width-to-height ratio ($W / H$).
- **First-Order Intensity Features (2):**
  - `mean_intensity` and `std_intensity`: Mean and standard deviation of pixel intensities strictly inside the segmented lesion ($M > 0$).
- **Second-Order GLCM Texture Features (5):**
  - Symmetric, normalized Gray-Level Co-occurrence Matrix (`levels = 256`, distance $d = 1$) computed on the lesion bounding box and averaged across four angles ($\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$): `contrast`, `dissimilarity`, `homogeneity`, `energy`, and `correlation`.

---

## 4. Repository Structure

```text
data-mining-project/
├── busbra_end_to_end_pipeline.ipynb  # End-to-end EDA, verification, feature extraction & model evaluation
├── src/busbra/
│   ├── __init__.py                   # Package initializer
│   ├── data.py                       # ZIP archive and UTF-8 BOM-safe CSV metadata reader
│   ├── preprocessing.py              # Bounding-box extraction, ROI cropping, letterboxing, normalization
│   ├── features.py                   # Shape, intensity, and GLCM texture feature extraction
│   ├── evaluation.py                 # Fold-level classification metrics and ROC-AUC computation
│   ├── visualize.py                  # Multi-model ROC curves and confusion matrix plotting
│   └── models/
│       ├── __init__.py
│       ├── decision_tree.py          # 5-fold CV Decision Tree training, OOF export, feature importances
│       ├── svm.py                    # 5-fold CV SVM pipeline with fold-internal StandardScaler
│       └── cnn.py                    # Shared SimpleUltrasoundCNN for CNN_Full and CNN_Lesion
├── data/
│   ├── raw/BUSBRA.zip                # Raw BUS-BRA archive (images, masks, bus_data.csv)
│   ├── splits/5_fold_case_split.csv  # Stratified case-grouped 5-fold assignment manifest
│   └── features/features_tabular.csv # Extracted 1,875 × 15 tabular feature dataset
├── outputs/
│   ├── figures/                      # Saved ROC curves, confusion matrices, tree plot & error examples
│   ├── metrics/                      # summary_results.csv and hyperparameter_tuning.csv
│   └── predictions/                  # Out-of-fold prediction CSVs for all four main conditions
├── design/
│   └── README.md                     # System architecture, data-flow contracts, and UML diagrams
├── requirements.txt                  # Python package dependencies
└── README.md                         # Project documentation
```

---

## 5. Setup & Reproducibility

Download the original `BUSBRA.zip` from the [BUS-BRA Zenodo record](https://doi.org/10.5281/zenodo.8231412) and place it at `data/raw/BUSBRA.zip`. The dataset is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep the archive's copyright and permission notice with any redistributed copy and cite the paper below.

Create a virtual environment and install the dependencies:

```bash
cd breast-ultrasound-ml-benchmark

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **Results:** See the aggregate comparison below. After running the notebook, look in `outputs/` for the generated metrics, figures, and predictions.
- **Interactive End-to-End Execution:** With `data/raw/BUSBRA.zip` in place, run the notebook for archive inspection, metadata/PNG dimension checks, `StratifiedGroupKFold` split generation, feature extraction, 5-fold model training, plotting, and error inspection. The notebook also reruns the exploratory parameter sweep and regenerates the main comparison tables.
- **Programmatic Module Usage:**

```python
import pandas as pd
from src.busbra.features import extract_dataset_features
from src.busbra.models.decision_tree import train_evaluate_decision_tree_cv
from src.busbra.models.svm import train_evaluate_svm_cv
from src.busbra.models.cnn import train_evaluate_cnn_cv

features_df = extract_dataset_features(
    zip_path="data/raw/BUSBRA.zip",
    split_csv_path="data/splits/5_fold_case_split.csv",
    output_csv_path="data/features/features_tabular.csv",
)

dt_summary, dt_folds, dt_oof, dt_importances = train_evaluate_decision_tree_cv(features_df, max_depth=5)
svm_summary, svm_folds, svm_oof = train_evaluate_svm_cv(features_df, regul_cost=1.0, kernel="rbf")
cnn_full_summary, _, _ = train_evaluate_cnn_cv("data/raw/BUSBRA.zip", "data/splits/5_fold_case_split.csv", mode="full")
cnn_lesion_summary, _, _ = train_evaluate_cnn_cv("data/raw/BUSBRA.zip", "data/splits/5_fold_case_split.csv", mode="lesion")
```

---

## 6. Results & Discussion

### Main Four-Condition Comparison

The main table shows the mean and standard deviation for the five case-grouped evaluation folds. Confusion-matrix counts come from pooled out-of-fold predictions for 1,875 images.

| Model | Accuracy | Precision | Recall | F1 | Mean Fold ROC-AUC | Pooled OOF AUC | TN / FP / FN / TP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree (max_depth=5) | 0.8496 ± 0.0179 | 0.7893 ± 0.0356 | 0.7333 ± 0.0566 | 0.7589 ± 0.0318 | 0.8671 ± 0.0159 | 0.8659 | 1148 / 120 / 162 / 445 |
| SVM (RBF, C=1.0) | 0.8635 ± 0.0127 | 0.8506 ± 0.0240 | 0.7019 ± 0.0278 | 0.7689 ± 0.0218 | 0.9142 ± 0.0052 | 0.9137 | 1193 / 75 / 181 / 426 |
| CNN_Full (20 epochs) | 0.6752 ± 0.0686 | 0.3469 ± 0.3364 | 0.2656 ± 0.2769 | 0.2768 ± 0.2535 | 0.7024 ± 0.0571 | 0.6204 | 1105 / 163 / 446 / 161 |
| CNN_Lesion (20 epochs) | 0.8085 ± 0.0172 | 0.7553 ± 0.0967 | 0.6458 ± 0.1411 | 0.6812 ± 0.0445 | 0.8695 ± 0.0289 | 0.8560 | 1124 / 144 / 215 / 392 |

- **SVM and decision tree.** RBF SVM led the four main conditions in mean fold ROC-AUC (0.9142). The decision tree identified 445 malignant images at its recorded operating point, compared with 426 for RBF SVM. RBF SVM produced 75 false positives, compared with 120 for the tree.
- **Exploratory tuning.** The highest mean fold AUC in the sweep was 0.9243 for kernel=linear, C=0.1. The sweep reused the same five folds. The main ROC plot shows the four main conditions, including RBF SVM.
- **CNN input comparison.** The lesion crop increased mean fold AUC from 0.7024 to 0.8695 and reduced false negatives from 446 to 215. The crop uses the dataset's expert mask.
- **Scope.** Decision Tree, SVM, and CNN_Lesion require expert annotations to build their inputs. Evaluation is internal to BUS-BRA.

The notebook includes the data exploration figures, comparisons, and SVM error examples. The supplementary figures are in `outputs/figures/`.

### Dataset Citation

Gomez-Flores, W., Gregorio-Calas, M. J., and de Albuquerque Pereira, W. C. (2024). BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems. *Medical Physics*, 51(4). https://doi.org/10.1002/mp.16812
