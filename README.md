# Plant Disease Classification — Computer Vision Final Project

Automated classification of **10 tomato leaf conditions** from the PlantVillage
dataset, comparing a **classical pipeline** (HOG + Linear SVM) against a
**deep transfer learning** approach (ResNet18 pre-trained on ImageNet).

The project covers the full computer vision workflow: data exploration,
stratified splitting, preprocessing, feature engineering, model training,
quantitative evaluation, error analysis, Grad-CAM interpretability, and
a confidence-threshold trade-off study for deployment.

## Quick results

| Model | Test accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| HOG + Linear SVM (baseline) | **56.8%** | 0.516 | 0.584 |
| ResNet18 (transfer learning) | **92.8%** | 0.903 | 0.928 |

The CNN improves accuracy by **+36 percentage points** over the classical
baseline and reaches ≥99% accuracy on the samples it predicts with
confidence ≥ 0.95 (≈66% of the test set), making it usable in a
"high-confidence-or-defer" deployment setting.

## Colab notebook

The CNN training notebook ([`05_cnn_training.ipynb`](notebooks/05_cnn_training.ipynb))
is designed to run on Google Colab with GPU acceleration. The button below
opens the notebook directly from this GitHub repo in a fresh Colab runtime:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/f-pili/plant-disease-cv/blob/main/notebooks/05_cnn_training.ipynb)

All other notebooks (exploration, preprocessing, HOG visualization, evaluation)
run comfortably on a laptop CPU.

## Repository structure

```
plant-disease-cv/
├── src/                              # Python modules
│   ├── dataset_split.py              # stratified 70/15/15 train/val/test split
│   ├── preprocessing.py              # torchvision transforms (train/eval)
│   ├── classical_model.py            # HOG + PCA + LinearSVC pipeline
│   └── generate_technical_analysis.py# builds TECHNICAL_ANALYSIS.pdf from results/
├── notebooks/
│   ├── 01_data_exploration.ipynb     # class distribution, sample images
│   ├── 02_preprocessing_test.ipynb   # preprocessing & augmentation demo
│   ├── 03_hog_visualization.ipynb    # HOG descriptor visualization
│   ├── 04_evaluation_comparison.ipynb# metrics, confusion matrices, Grad-CAM
│   └── 05_cnn_training.ipynb         # ResNet18 transfer learning (Colab)
├── results/
│   ├── splits/                       # train.csv, val.csv, test.csv
│   ├── models/                       # trained pipeline + ResNet18 weights
│   ├── *.png                         # plots (confusion matrices, curves, Grad-CAM, …)
│   └── *.csv                         # metric tables and error analyses
├── data/tomato/                      # PlantVillage Tomato images (10 class folders)
├── TECHNICAL_ANALYSIS.pdf            # 9-page technical report (regenerable, see below)
├── requirements.txt
└── README.md
```

## Setup

### Prerequisites

- Python 3.10+
- ~2 GB free disk space for the dataset
- A GPU is recommended for the CNN (or use the provided Colab notebook)

### 1. Clone and create the environment

```bash
git clone https://github.com/f-pili/plant-disease-cv.git
cd plant-disease-cv

python -m venv venv
source venv/bin/activate          # macOS / Linux
# .\venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Download the dataset

The project uses the **Tomato subset** of the
[PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
(10 classes, ~18k images).

Place the 10 class folders (e.g. `Tomato___Bacterial_spot`,
`Tomato___Early_blight`, …, `Tomato___healthy`) under:

```
data/tomato/
```

## Running the pipeline

The steps below reproduce the full project end-to-end.

### Step 1 — Create the train/val/test splits

```bash
python src/dataset_split.py
```

Produces `results/splits/train.csv`, `val.csv`, `test.csv` (stratified 70/15/15).

### Step 2 — Explore the data (optional)

```bash
jupyter lab notebooks/01_data_exploration.ipynb
```

Generates `class_distribution.png` and `sample_per_class.png`.

### Step 3 — Train the classical baseline (HOG + SVM)

```bash
python src/classical_model.py
```

Extracts HOG features, fits `StandardScaler → PCA(500) → LinearSVC`, and saves
the pipeline + predictions to `results/models/`. Runs on CPU in a few minutes.

### Step 4 — Train the CNN (ResNet18 transfer learning)

Open [`notebooks/05_cnn_training.ipynb`](notebooks/05_cnn_training.ipynb)
in **[Google Colab](https://colab.research.google.com/github/f-pili/plant-disease-cv/blob/main/notebooks/05_cnn_training.ipynb)**
(recommended — uses a free GPU) and run all cells.

The notebook saves the trained weights (`cnn_resnet18.pth`) and prediction
artifacts to `results/models/`.

### Step 5 — Evaluate and compare

```bash
jupyter lab notebooks/04_evaluation_comparison.ipynb
```

Produces all comparison artifacts:
confusion matrices, per-class metrics, top confusions, Grad-CAM visualizations,
training curves, failure analysis, and the confidence-threshold trade-off.

## Pipeline and architecture

### Dataset

- **Source**: PlantVillage (tomato subset)
- **Classes (10)**: Bacterial spot, Early blight, Late blight, Leaf Mold,
  Septoria leaf spot, Spider mites (Two-spotted spider mite), Target Spot,
  Tomato Yellow Leaf Curl Virus, Tomato mosaic virus, healthy
- **Split**: stratified 70% train / 15% val / 15% test, fixed seed (42)

### Preprocessing

Implemented in [`src/preprocessing.py`](src/preprocessing.py):

- **Common**: resize to 224×224, convert to tensor, normalize with
  ImageNet statistics (mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]).
- **Training augmentation only**: random horizontal flip, random rotation
  (±15°), color jitter (brightness/contrast/saturation 0.2, hue 0.05).
- **Validation / test**: deterministic — no augmentation.

### Model 1 — Classical baseline (HOG + Linear SVM)

Implemented in [`src/classical_model.py`](src/classical_model.py):

1. Grayscale + resize to 128×128.
2. **HOG descriptor**: 9 orientations, 8×8 px cells, 2×2 cell blocks,
   L2-Hys normalization, sqrt transform (to reduce shadow effects).
3. **Pipeline**: `StandardScaler → PCA (500 components) → LinearSVC` (C = 1.0).
4. Balanced subsampling (500 images / class) to keep training tractable.

This baseline establishes how far traditional, hand-engineered features can go.

### Model 2 — Deep transfer learning (ResNet18)

Implemented in [`notebooks/05_cnn_training.ipynb`](notebooks/05_cnn_training.ipynb):

- **Backbone**: ResNet18 with ImageNet pre-trained weights, **frozen**.
- **New classification head**: `Linear(512 → 10)` — only this layer is trained.
- **Optimizer**: Adam, learning rate = 1e-3.
- **Training**: 8 epochs, batch size 32, cross-entropy loss, on GPU (Colab).
- **Augmentation**: same as the training transform described above.

Freezing the backbone keeps the run short and demonstrates how much can be
achieved by re-using generic visual features.

### Evaluation and analysis ([`04_evaluation_comparison.ipynb`](notebooks/04_evaluation_comparison.ipynb))

- Accuracy, macro/weighted precision/recall/F1, per-class classification reports
- Confusion matrices side-by-side (HOG+SVM vs. ResNet18)
- Top confusions and high/low-confidence failure analyses
- **Grad-CAM** on healthy and Early-blight samples to confirm the CNN
  attends to lesion regions rather than background
- **Confidence-threshold trade-off**: accepted-sample ratio vs. accuracy

## Summary of results

### Headline metrics (test set)

| Metric | HOG + LinearSVM | ResNet18 transfer |
|---|---|---|
| Accuracy | 0.568 | **0.928** |
| Precision (macro) | 0.508 | **0.901** |
| Recall (macro) | 0.547 | **0.908** |
| F1 (macro) | 0.516 | **0.903** |
| F1 (weighted) | 0.584 | **0.928** |

Full table: [`results/metrics_comparison.csv`](results/metrics_comparison.csv).

### Confidence-threshold trade-off (ResNet18)

| Threshold | % accepted | Accuracy on accepted |
|---|---|---|
| 0.50 | 96.5% | 94.5% |
| 0.70 | 88.4% | 97.1% |
| 0.90 | 74.3% | 99.2% |
| 0.95 | 66.0% | **99.7%** |
| 0.99 | 47.2% | **99.8%** |

This enables a **"high-confidence-or-defer"** deployment: above 0.95 confidence
the model is almost never wrong, and the remaining ~34% of samples can be
routed to a human expert.

### Where the CNN still struggles

Top residual confusions (from [`results/cnn_top_confusions.csv`](results/cnn_top_confusions.csv)):

- *Septoria leaf spot* → *Early blight* (16 cases, ≈6% of true class)
- *Bacterial spot* → *Early blight* (12 cases)
- *Early blight* ↔ *Late blight* (mutual confusion, ~9 each direction)

These are all between visually similar foliar lesions, consistent with the
Grad-CAM evidence that the model focuses on the right regions but can be
fooled by lesion appearance overlap between diseases.

### Key artifacts in `results/`

- [`confusion_matrices.png`](results/confusion_matrices.png) — side-by-side comparison
- [`models_comparison_bars.png`](results/models_comparison_bars.png) — metric bars
- [`cnn_training_curves.png`](results/cnn_training_curves.png) — loss/accuracy over epochs
- [`gradcam_early_blight.png`](results/gradcam_early_blight.png),
  [`gradcam_healthy.png`](results/gradcam_healthy.png) — interpretability
- [`confidence_threshold_tradeoff.png`](results/confidence_threshold_tradeoff.png)
- [`failure_analysis_high_conf.png`](results/failure_analysis_high_conf.png),
  [`failure_analysis_low_conf.png`](results/failure_analysis_low_conf.png)
- [`hog_visualization.png`](results/hog_visualization.png),
  [`preprocessing_before_after.png`](results/preprocessing_before_after.png),
  [`preprocessing_augmentation.png`](results/preprocessing_augmentation.png)

## Technical Analysis Document

A 9-page PDF report ([TECHNICAL_ANALYSIS.pdf](TECHNICAL_ANALYSIS.pdf)) covers
the full exam brief: Problem Statement, Methodology, Experimental Results,
Failure Analysis, and Ethical Considerations.

The document is **regenerable** — all numbers and figures are read at runtime
from the CSVs and PNGs already in `results/`, so re-running the script
after a fresh training pass keeps the report in sync:

```bash
python src/generate_technical_analysis.py
```

`fpdf2` (already in `requirements.txt`) is the only extra dependency.

## Notes

- `data/`, `venv/`, model weights (`*.pth`, `*.joblib`) and `__pycache__/` are
  excluded from git via [`.gitignore`](.gitignore). Re-run the pipeline (or
  open the Colab notebook) to regenerate them.
- All experiments use a fixed random seed (42) for reproducibility.
