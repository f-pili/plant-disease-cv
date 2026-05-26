"""
Classical model: HOG (feature extraction) + SVM (classification).

Pipeline:
1. Load images from split CSV files
2. Convert each image to 128x128 grayscale
3. Extract HOG features
4. (Optional) Reduce dimensionality with PCA
5. Train a linear SVM
6. Evaluate on validation and test sets

This model serves as the BASELINE for comparison with the CNN.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib


# ============================================================
# CONFIGURATION
# ============================================================

# Size to which images are resized before HOG extraction.
# Smaller = faster but less detail. 128x128 is a good trade-off.
HOG_IMG_SIZE = 128

# HOG parameters (standard from the literature)
HOG_PARAMS = {
    "orientations": 9,            # 9 bins for gradient direction
    "pixels_per_cell": (8, 8),    # each cell covers 8x8 pixels
    "cells_per_block": (2, 2),    # 2x2 cell blocks for normalisation
    "block_norm": "L2-Hys",       # normalisation type
    "transform_sqrt": True,       # apply sqrt beforehand to reduce shadow effects
}

# Number of images PER CLASS to use during training (for speed)
N_PER_CLASS_TRAIN = 500

# Number of PCA components (None = no PCA)
PCA_COMPONENTS = 500


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_hog_features(image_path: str) -> np.ndarray:
    """
    Extracts the HOG feature vector from a single image.

    Steps:
    1. Load with OpenCV (in BGR)
    2. Convert to grayscale
    3. Resize to HOG_IMG_SIZE
    4. Compute HOG

    Returns:
        1D HOG feature vector.
    """
    # Load directly in grayscale (faster than converting afterwards)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    # Resize
    img = cv2.resize(img, (HOG_IMG_SIZE, HOG_IMG_SIZE))

    # Extract HOG
    features = hog(img, **HOG_PARAMS)

    return features


def extract_features_batch(df: pd.DataFrame, label_encoder: LabelEncoder = None):
    """
    Extracts HOG features for all images in a DataFrame.

    Args:
        df: DataFrame with columns 'filepath' and 'label'.
        label_encoder: if provided, uses this existing encoder
                       (for consistency across train/val/test).

    Returns:
        X: matrix (n_samples, n_features) of HOG features.
        y: vector (n_samples,) of integer-encoded labels.
        label_encoder: the encoder used (to be reused for val/test).
    """
    print(f"  Extracting features from {len(df)} images...")
    start = time.time()

    features_list = []
    for idx, row in enumerate(df.itertuples(), 1):
        try:
            features = extract_hog_features(row.filepath)
            features_list.append(features)
        except Exception as e:
            print(f"    Error on {row.filepath}: {e}")
            continue

        # Print progress every 500 images
        if idx % 500 == 0:
            print(f"    {idx}/{len(df)} processed...")

    X = np.array(features_list)

    # Encode labels: from strings to integers (0, 1, 2, ...)
    if label_encoder is None:
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(df["label"])
    else:
        y = label_encoder.transform(df["label"])

    elapsed = time.time() - start
    print(f"  ✓ Done in {elapsed:.1f}s | X shape: {X.shape}")

    return X, y, label_encoder


# ============================================================
# TRAINING SET SUBSAMPLING
# ============================================================

def subsample_balanced(df: pd.DataFrame, n_per_class: int, seed: int = 42):
    """
    Draws at most n_per_class samples per class.

    Ensures a balanced dataset (useful for SVM with imbalanced classes).
    """
    parts = []
    for label in sorted(df["label"].unique()):
        class_df = df[df["label"] == label]
        # If a class has fewer than n_per_class samples, take all of them
        n = min(n_per_class, len(class_df))
        parts.append(class_df.sample(n=n, random_state=seed))

    result = pd.concat(parts).sample(frac=1, random_state=seed)  # shuffle
    print(f"  Subsample: {len(result)} images ({n_per_class} per class target)")
    return result


# ============================================================
# TRAINING PIPELINE
# ============================================================

def build_classical_pipeline():
    """
    Builds the scikit-learn pipeline: StandardScaler -> PCA -> LinearSVC.

    A sklearn "Pipeline" applies multiple transformations in sequence,
    then the final classifier. Advantage: the same transformations are
    applied consistently to both train and test data.
    """
    return Pipeline([
        ("scaler", StandardScaler()),                  # normalise each feature
        ("pca", PCA(n_components=PCA_COMPONENTS,
                    random_state=42)),                 # reduce dimensionality
        ("svm", LinearSVC(C=1.0,
                          max_iter=5000,
                          random_state=42,
                          dual="auto")),               # linear SVM
    ])


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent
    SPLITS_DIR = PROJECT_ROOT / "results" / "splits"
    MODELS_DIR = PROJECT_ROOT / "results" / "models"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("CLASSICAL MODEL: HOG + SVM")
    print("="*60)

    # 1. Load splits
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")
    print(f"\nDataset loaded: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")

    # 2. Subsample the training set
    print("\n[1/4] Subsampling training set...")
    train_df_small = subsample_balanced(train_df, N_PER_CLASS_TRAIN)

    # 3. HOG feature extraction
    print("\n[2/4] Extracting HOG features from training set...")
    X_train, y_train, le = extract_features_batch(train_df_small)

    print("\n[2/4] Extracting HOG features from validation set...")
    X_val, y_val, _ = extract_features_batch(val_df, label_encoder=le)

    print("\n[2/4] Extracting HOG features from test set...")
    X_test, y_test, _ = extract_features_batch(test_df, label_encoder=le)

    # 4. Train pipeline
    print("\n[3/4] Training Pipeline (Scaler + PCA + LinearSVC)...")
    start = time.time()
    pipeline = build_classical_pipeline()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - start
    print(f"  ✓ Training completed in {train_time:.1f}s")

    # 5. Evaluation
    print("\n[4/4] Evaluating...")

    y_train_pred = pipeline.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)

    y_val_pred = pipeline.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)

    y_test_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)

    print(f"\n  Train Accuracy:      {train_acc:.4f}")
    print(f"  Validation Accuracy: {val_acc:.4f}")
    print(f"  Test Accuracy:       {test_acc:.4f}")

    # Detailed report on the test set
    class_names = le.classes_
    class_names_short = [c.replace("Tomato___", "") for c in class_names]

    print(f"\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred,
                                target_names=class_names_short,
                                digits=3))

    # 6. Save model and results
    joblib.dump(pipeline, MODELS_DIR / "classical_pipeline.joblib")
    joblib.dump(le, MODELS_DIR / "classical_label_encoder.joblib")

    # Save predictions for later analysis
    np.savez(MODELS_DIR / "classical_predictions.npz",
             y_train=y_train, y_train_pred=y_train_pred,
             y_val=y_val, y_val_pred=y_val_pred,
             y_test=y_test, y_test_pred=y_test_pred,
             class_names=class_names)

    print(f"\n✓ Model saved to {MODELS_DIR}")
    print("="*60)
