"""
Module for splitting the PlantVillage Tomato dataset into train/val/test sets.

The split is stratified: it preserves the same class proportions
across all three subsets.

Output: three CSV files in results/splits/ with image paths
and their corresponding labels.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def build_dataframe(data_dir: Path) -> pd.DataFrame:
    """
    Scans the dataset folder and builds a DataFrame containing:
    - full file path
    - class name (label)

    Args:
        data_dir: Path to the folder containing the class sub-folders.

    Returns:
        DataFrame with columns 'filepath' and 'label'.
    """
    records = []

    for class_dir in sorted(data_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        # Collect all images for this class
        images = list(class_dir.glob("*.JPG")) + \
                 list(class_dir.glob("*.jpg")) + \
                 list(class_dir.glob("*.png"))

        for img_path in images:
            records.append({
                "filepath": str(img_path),
                "label": class_dir.name
            })

    df = pd.DataFrame(records)
    print(f"Dataset built: {len(df)} images total, "
          f"{df['label'].nunique()} classes")
    return df


def stratified_split(df: pd.DataFrame,
                     train_size: float = 0.70,
                     val_size: float = 0.15,
                     test_size: float = 0.15,
                     seed: int = 42):
    """
    Splits the dataset into train/val/test while preserving class proportions.

    Args:
        df: DataFrame with columns 'filepath' and 'label'.
        train_size: fraction for training (default 0.70).
        val_size: fraction for validation (default 0.15).
        test_size: fraction for test (default 0.15).
        seed: random seed for reproducibility.

    Returns:
        Tuple (train_df, val_df, test_df).
    """
    # Proportions must sum to 1
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, \
        "Proportions must sum to 1.0"

    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        train_size=train_size,
        stratify=df["label"],   # preserves class proportions
        random_state=seed
    )

    # Second split: separate val and test from "temp"
    # Compute the relative proportion of val with respect to (val+test)
    rel_val_size = val_size / (val_size + test_size)

    val_df, test_df = train_test_split(
        temp_df,
        train_size=rel_val_size,
        stratify=temp_df["label"],
        random_state=seed
    )

    print(f"\nSplit completed:")
    print(f"  Train:      {len(train_df):>6d} images  ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Validation: {len(val_df):>6d} images  ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  Test:       {len(test_df):>6d} images  ({len(test_df)/len(df)*100:.1f}%)")

    return train_df, val_df, test_df


def save_splits(train_df: pd.DataFrame,
                val_df: pd.DataFrame,
                test_df: pd.DataFrame,
                output_dir: Path):
    """Saves the three DataFrames as CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    print(f"\nFiles saved to: {output_dir}")


# Allows running this file directly from the terminal
if __name__ == "__main__":
    # Paths relative to the project root
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data" / "tomato"
    OUTPUT_DIR = PROJECT_ROOT / "results" / "splits"

    print(f"Dataset: {DATA_DIR}")

    df = build_dataframe(DATA_DIR)
    train_df, val_df, test_df = stratified_split(df)
    save_splits(train_df, val_df, test_df, OUTPUT_DIR)

    print("\n✓ Split completed successfully!")
