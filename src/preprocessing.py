"""
Preprocessing module for PlantVillage Tomato images.

Defines the transforms to apply to:
- Training set (with data augmentation for robustness)
- Validation/Test set (deterministic, no augmentation)

Transforms are compatible with PyTorch.
"""

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms


# Standard size to which all images will be resized.
# 224x224 is the standard size for models pre-trained on ImageNet
# (ResNet, MobileNet, etc.) — avoids modifying the network architecture.
IMG_SIZE = 224

# ImageNet statistics (per-channel means and standard deviations for RGB).
# Used for normalisation: makes our inputs "compatible"
# with the distribution on which pre-trained models were trained.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms():
    """
    Returns the transforms for the TRAINING set.

    Includes random data augmentation to increase apparent data diversity
    and reduce overfitting.
    """
    return transforms.Compose([
        # 1. Resize to 224x224
        transforms.Resize((IMG_SIZE, IMG_SIZE)),

        # 2. Augmentation: random horizontal flip (50% probability)
        transforms.RandomHorizontalFlip(p=0.5),

        # 3. Augmentation: random rotation up to ±15 degrees
        transforms.RandomRotation(degrees=15),

        # 4. Augmentation: slight colour/brightness variations
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05
        ),

        # 5. Convert to PyTorch tensor (values in [0, 1])
        transforms.ToTensor(),

        # 6. Normalise with ImageNet statistics
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms():
    """
    Returns the transforms for VALIDATION and TEST sets.

    NO augmentation: evaluation data must remain deterministic
    and "clean" to obtain reliable metrics.
    """
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image_pil(filepath: str) -> Image.Image:
    """
    Loads an image from disk in PIL format.

    Handles images in modes other than RGB
    (e.g. RGBA, grayscale) by always converting to RGB.
    """
    img = Image.open(filepath)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def load_image_cv(filepath: str) -> np.ndarray:
    """
    Loads an image from disk as a NumPy array.

    Useful for the classical pipeline (HOG+SVM) which works with
    NumPy arrays. Returns the image in RGB format
    (OpenCV defaults to BGR, so we convert it).
    """
    img = cv2.imread(filepath)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {filepath}")
    # OpenCV reads in BGR; convert to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img
