# Breast Cancer Classification Using Neural Networks

## 📌 Overview

This project aims to classify breast tumors as **Malignant (0)** or **Benign (1)** using a neural network built with TensorFlow/Keras. The model is trained on the **Breast Cancer Wisconsin (Diagnostic)** dataset, which contains 30 numeric features derived from digitized images of fine needle aspirates (FNA) of breast masses.

Early and accurate diagnosis of breast cancer is critical. This project demonstrates how deep learning can assist medical professionals by providing a fast, reliable, and objective classification tool.

## 📊 Dataset

- **Source**: `sklearn.datasets.load_breast_cancer`
- **Samples**: 569
- **Features**: 30 numeric (mean, standard error, and worst values of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension)
- **Target**: 
  - 0 → Malignant (212 samples)
  - 1 → Benign (357 samples)
- **Missing values**: None

## ⚙️ Project Workflow

### 1. Data Preprocessing
- Loaded dataset directly from `scikit-learn`.
- Split into **training (80%)** and **testing (20%)** with stratification to preserve class distribution.
- Applied **StandardScaler** to normalize features (zero mean, unit variance).
- Performed **5‑Fold Stratified K‑Fold Cross‑Validation** to evaluate the baseline model robustly (mean accuracy ≈ 97.37%).

### 2. Model Architecture

#### Baseline Model
```python
Sequential([
    Dense(15, activation='relu', input_shape=(30,)),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])
