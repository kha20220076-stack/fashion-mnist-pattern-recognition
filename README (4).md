# Fashion-MNIST Clothing Classification
### Pattern Recognition Course — Milestone 2

A complete machine learning pipeline for classifying clothing items from the [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) dataset into 10 categories using a Convolutional Neural Network (CNN).

---

## Problem Statement

Given a grayscale 28×28 pixel image of a clothing article, classify it into one of 10 categories:

| Label | Class | Label | Class |
|-------|-------|-------|-------|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle Boot |

---

## Results Summary

| Model | Validation Accuracy |
|-------|-------------------|
| Majority-Class Baseline | 10.00% |
| k-Nearest Neighbors (k=5) | 85.40% |
| **CNN (ours)** | **92.68%** |

---

## Repository Structure

```
fashion-mnist-pattern-recognition/
│
├── fashion_mnist_pipeline.py   # Main pipeline: data, baselines, CNN, evaluation
├── requirements.txt            # Python dependencies
├── training_log.csv            # Per-epoch train/val accuracy and loss (30 epochs)
│
├── notebooks/
│   └── Fashion_MNIST_Pipeline.ipynb   # Full Jupyter notebook walkthrough
│
├── plots/
│   ├── training_curves.png     # Accuracy & loss curves over 30 epochs
│   ├── confusion_matrix.png    # Row-normalized confusion matrix (val set)
│   └── model_comparison.png    # Baseline vs CNN accuracy comparison
│
└── checkpoints/
    └── best_model.keras        # Best model weights (saved by ModelCheckpoint)
```

---

## Setup & Installation

### Requirements
- Python 3.9+
- TensorFlow 2.12+
- scikit-learn, matplotlib, numpy

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the full pipeline

```bash
python fashion_mnist_pipeline.py
```

This will:
1. Download Fashion-MNIST automatically (via Keras)
2. Preprocess and split the data
3. Train the k-NN baseline
4. Train the CNN with callbacks
5. Evaluate on the validation set
6. Save training logs and generate all plots

### Run the Jupyter notebook

```bash
jupyter notebook notebooks/Fashion_MNIST_Pipeline.ipynb
```

---

## Model Architecture

```
Input (28×28×1)
  → Conv2D(32, 3×3) + BatchNorm + ReLU
  → MaxPooling2D(2×2)
  → Conv2D(64, 3×3) + BatchNorm + ReLU
  → MaxPooling2D(2×2)
  → Dropout(0.25)
  → Flatten
  → Dense(128) + BatchNorm + ReLU
  → Dropout(0.50)
  → Dense(10, softmax)
```

**Total parameters:** ~421,642

---

## Training Strategy

| Setting | Value |
|---------|-------|
| Optimizer | Adam (lr=0.001) |
| Loss | Sparse Categorical Cross-Entropy |
| Batch size | 64 |
| Max epochs | 30 |
| LR Schedule | ReduceLROnPlateau (factor=0.5, patience=3) |
| Early stopping | patience=5, monitor=val_accuracy |
| Augmentation | Horizontal flip, ±10% width/height shift |

---

## Training Curves

![Training Curves](plots/training_curves.png)

## Confusion Matrix

![Confusion Matrix](plots/confusion_matrix.png)

---

## Dataset

- **Name:** Fashion-MNIST
- **Source:** [Zalando Research](https://github.com/zalandoresearch/fashion-mnist)
- **Size:** 70,000 images (60,000 train / 10,000 test)
- **Image size:** 28×28 grayscale
- **Classes:** 10 (balanced, 7,000 per class)
- **License:** MIT

---

## Reproducibility

All experiments use a fixed random seed (`SEED = 42`) for full reproducibility.

```python
np.random.seed(42)
tf.random.set_seed(42)
```

---

## References

- Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747
- LeCun, Y., Bengio, Y., & Hinton, G. (2015). *Deep learning.* Nature, 521(7553), 436–444.
