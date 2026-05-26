# Plant Disease Classification - Computer Vision Final Project

Automated classification of 10 tomato leaf conditions from the PlantVillage
dataset, comparing a classical pipeline (HOG + Linear SVM) with deep
transfer learning (ResNet18).

> README in progress. Detailed documentation will be added shortly.

## Quick results

- Classical baseline (HOG + LinearSVM): **56.8% test accuracy**
- Deep learning model (ResNet18 transfer): **92.8% test accuracy**

## Repository structure

- `src/` — Python modules (preprocessing, classical model)
- `notebooks/` — Jupyter notebooks for exploration, training, evaluation
- `results/` — generated artifacts: metrics, plots, Grad-CAM, confusion matrices
- `requirements.txt` — Python dependencies
