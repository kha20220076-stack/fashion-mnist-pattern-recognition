"""
================================================================================
Fashion-MNIST Clothing Classification Pipeline
Pattern Recognition Course — Milestone 2
================================================================================

Dataset : Fashion-MNIST (Zalando Research)
          https://github.com/zalandoresearch/fashion-mnist

Pipeline:
  1. Data loading & preprocessing
  2. Baseline 1 — Majority-class classifier
  3. Baseline 2 — k-Nearest Neighbors (k=5)
  4. Main model — Shallow CNN (2 Conv blocks + Dense head)
  5. Training with Adam + ReduceLROnPlateau + EarlyStopping
  6. Evaluation — accuracy, per-class F1, confusion matrix
  7. Plot generation — training curves, confusion matrix, model comparison

Usage:
  python fashion_mnist_pipeline.py

Requirements:
  pip install -r requirements.txt
================================================================================
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

try:
    import tensorflow as tf
    tf.random.set_seed(SEED)
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[WARNING] TensorFlow not found. CNN training will be skipped.")
    print("          Install with: pip install tensorflow")

# ── Constants ──────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot'
]
NUM_CLASSES  = 10
IMG_SIZE     = 28
PLOTS_DIR    = 'plots'
os.makedirs(PLOTS_DIR, exist_ok=True)


# ==============================================================================
# 1. DATA LOADING & PREPROCESSING
# ==============================================================================

def load_and_preprocess():
    """
    Load Fashion-MNIST via Keras (auto-downloads on first run).
    Applies normalization and creates an 80/20 train/val split.

    Returns:
        X_train, y_train : 48,000 training samples
        X_val,   y_val   : 12,000 validation samples
        X_test,  y_test  : 10,000 test samples (hold-out)
    """
    print("=" * 60)
    print("STEP 1: Loading & Preprocessing Data")
    print("=" * 60)

    if TF_AVAILABLE:
        (X_train_full, y_train_full), (X_test, y_test) = \
            tf.keras.datasets.fashion_mnist.load_data()
    else:
        # Fallback: load via scikit-learn / OpenML
        from sklearn.datasets import fetch_openml
        print("Fetching via OpenML (first run may take ~1 min)...")
        ds = fetch_openml('Fashion-MNIST', version=1, as_frame=False)
        X  = ds.data.reshape(-1, IMG_SIZE, IMG_SIZE).astype('uint8')
        y  = ds.target.astype(int)
        X_train_full, X_test = X[:60000], X[60000:]
        y_train_full, y_test = y[:60000], y[60000:]

    # Normalize pixel values: [0, 255] → [0.0, 1.0]
    X_train_full = X_train_full.astype('float32') / 255.0
    X_test       = X_test.astype('float32') / 255.0

    # Train / Validation split (80 / 20 of official 60k training set)
    VAL_SIZE = 12000
    X_val,   y_val   = X_train_full[-VAL_SIZE:], y_train_full[-VAL_SIZE:]
    X_train, y_train = X_train_full[:-VAL_SIZE], y_train_full[:-VAL_SIZE]

    print(f"  Training set   : {X_train.shape}  —  {len(X_train):,} samples")
    print(f"  Validation set : {X_val.shape}  —  {len(X_val):,} samples")
    print(f"  Test set       : {X_test.shape}  —  {len(X_test):,} samples")
    print(f"  Pixel range    : [{X_train.min():.1f}, {X_train.max():.1f}]")
    print()

    return X_train, y_train, X_val, y_val, X_test, y_test


# ==============================================================================
# 2. BASELINE 1 — MAJORITY CLASS
# ==============================================================================

def majority_class_baseline(y_train, y_val):
    """
    Predicts the most frequent class for every input.
    Expected accuracy on balanced dataset: 10%.
    """
    print("=" * 60)
    print("STEP 2: Majority-Class Baseline")
    print("=" * 60)

    majority = np.bincount(y_train).argmax()
    y_pred   = np.full_like(y_val, fill_value=majority)
    acc      = np.mean(y_pred == y_val)

    print(f"  Majority class : {majority} ({CLASS_NAMES[majority]})")
    print(f"  Val Accuracy   : {acc:.4f}  ({acc*100:.1f}%)")
    print()
    return acc


# ==============================================================================
# 3. BASELINE 2 — k-NEAREST NEIGHBORS
# ==============================================================================

def knn_baseline(X_train, y_train, X_val, y_val, k=5, n_train=10000):
    """
    Flatten images to 784-d vectors and classify with k-NN.
    Uses a 10k-sample subset for speed.

    Args:
        k        : number of neighbors
        n_train  : subset size for training (full set is slow on CPU)
    """
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score, classification_report

    print("=" * 60)
    print(f"STEP 3: k-NN Baseline (k={k}, training on {n_train:,} samples)")
    print("=" * 60)

    idx        = np.random.choice(len(X_train), n_train, replace=False)
    X_tr_flat  = X_train[idx].reshape(n_train, -1)
    X_val_flat = X_val.reshape(len(X_val), -1)

    knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1, metric='euclidean')
    knn.fit(X_tr_flat, y_train[idx])

    y_pred = knn.predict(X_val_flat)
    acc    = accuracy_score(y_val, y_pred)

    print(f"  Val Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print()
    print(classification_report(y_val, y_pred, target_names=CLASS_NAMES))
    return knn, acc


# ==============================================================================
# 4. CNN ARCHITECTURE
# ==============================================================================

def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=NUM_CLASSES):
    """
    Shallow CNN with 2 convolutional blocks + dense classifier head.

    Architecture:
        Input (28×28×1)
        → Conv2D(32, 3×3, same) + BatchNorm + ReLU  → MaxPool(2×2)
        → Conv2D(64, 3×3, same) + BatchNorm + ReLU  → MaxPool(2×2)
        → Dropout(0.25)
        → Flatten
        → Dense(128) + BatchNorm + ReLU
        → Dropout(0.50)
        → Dense(10, softmax)

    Design rationale:
        - Conv layers learn spatially local, translation-invariant features
        - BatchNorm stabilizes activations and accelerates convergence
        - MaxPool provides spatial downsampling and mild invariance
        - Two Dropout layers prevent co-adaptation and overfitting
        - Shallow depth is appropriate for 28×28 grayscale images
    """
    model = tf.keras.Sequential([
        # ── Block 1: low-level features (edges, curves) ──────────
        tf.keras.layers.Conv2D(32, (3, 3), padding='same',
                               input_shape=input_shape, name='conv1'),
        tf.keras.layers.BatchNormalization(name='bn1'),
        tf.keras.layers.Activation('relu', name='relu1'),
        tf.keras.layers.MaxPooling2D((2, 2), name='pool1'),

        # ── Block 2: mid-level features (textures, patterns) ─────
        tf.keras.layers.Conv2D(64, (3, 3), padding='same', name='conv2'),
        tf.keras.layers.BatchNormalization(name='bn2'),
        tf.keras.layers.Activation('relu', name='relu2'),
        tf.keras.layers.MaxPooling2D((2, 2), name='pool2'),
        tf.keras.layers.Dropout(0.25, name='drop1'),

        # ── Classifier head ───────────────────────────────────────
        tf.keras.layers.Flatten(name='flatten'),
        tf.keras.layers.Dense(128, name='fc1'),
        tf.keras.layers.BatchNormalization(name='bn3'),
        tf.keras.layers.Activation('relu', name='relu3'),
        tf.keras.layers.Dropout(0.50, name='drop2'),
        tf.keras.layers.Dense(num_classes, activation='softmax', name='output'),
    ], name='FashionMNIST_CNN')

    return model


# ==============================================================================
# 5. TRAINING PIPELINE
# ==============================================================================

def train_cnn(X_train, y_train, X_val, y_val,
              epochs=30, batch_size=64, learning_rate=1e-3):
    """
    Compile and train the CNN with:
      - Adam optimizer + ReduceLROnPlateau schedule
      - EarlyStopping (patience=5, restores best weights)
      - ModelCheckpoint (saves best val_accuracy checkpoint)
      - CSVLogger (saves per-epoch metrics to training_log.csv)
      - ImageDataGenerator for on-the-fly data augmentation

    Args:
        epochs        : maximum number of training epochs
        batch_size    : mini-batch size
        learning_rate : initial Adam learning rate

    Returns:
        model   : trained Keras model (best weights restored)
        history : Keras History object
    """
    print("=" * 60)
    print("STEP 4: Training CNN")
    print("=" * 60)

    # Add channel dimension: (N, 28, 28) → (N, 28, 28, 1)
    X_tr = X_train[..., np.newaxis]
    X_v  = X_val[...,  np.newaxis]

    model = build_cnn()
    model.summary()
    print()

    # ── Compile ───────────────────────────────────────────────────
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # ── Callbacks ─────────────────────────────────────────────────
    callbacks = [
        # Stop early if val_accuracy stagnates; restore best weights
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=5,
            restore_best_weights=True, verbose=1
        ),
        # Reduce LR when val_loss plateaus
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3,
            min_lr=1e-6, verbose=1
        ),
        # Save best model checkpoint
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join('checkpoints', 'best_model.keras'),
            monitor='val_accuracy', save_best_only=True, verbose=0
        ),
        # Log metrics to CSV
        tf.keras.callbacks.CSVLogger('training_log.csv', append=False),
    ]

    os.makedirs('checkpoints', exist_ok=True)

    # ── Data Augmentation ─────────────────────────────────────────
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        horizontal_flip=True,       # clothes are horizontally symmetric
        width_shift_range=0.10,     # ±10% lateral shift
        height_shift_range=0.10,    # ±10% vertical shift
    )
    datagen.fit(X_tr)

    # ── Train ─────────────────────────────────────────────────────
    history = model.fit(
        datagen.flow(X_tr, y_train, batch_size=batch_size),
        steps_per_epoch=len(X_tr) // batch_size,
        validation_data=(X_v, y_val),
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    best_val_acc   = max(history.history['val_accuracy'])
    best_epoch     = np.argmax(history.history['val_accuracy']) + 1
    print(f"\n  Best Val Accuracy : {best_val_acc:.4f} at epoch {best_epoch}")
    print()
    return model, history


# ==============================================================================
# 6. EVALUATION
# ==============================================================================

def evaluate(model, X_test, y_test):
    """
    Evaluate the trained CNN on the held-out test set.
    Reports overall accuracy, per-class precision/recall/F1,
    and returns the confusion matrix.
    """
    from sklearn.metrics import (accuracy_score, classification_report,
                                  confusion_matrix)

    print("=" * 60)
    print("STEP 5: Evaluation on Validation Set")
    print("=" * 60)

    X_t      = X_test[..., np.newaxis]
    y_probs  = model.predict(X_t, verbose=0)
    y_pred   = np.argmax(y_probs, axis=1)

    acc = accuracy_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred)

    print(f"  Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print()
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES,
                                 digits=4))
    return acc, y_pred, cm


# ==============================================================================
# 7. PLOT GENERATION
# ==============================================================================

BLUE   = '#3949ab'
GREEN  = '#00897b'
RED    = '#e53935'
ORANGE = '#f57c00'
BG     = '#fafafa'
PANEL  = '#f5f5f5'


def plot_training_curves(history):
    """Plot accuracy and loss curves; save to plots/training_curves.png."""
    epochs = range(1, len(history.history['accuracy']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor(BG)

    # Accuracy
    ax1.set_facecolor(PANEL)
    ax1.plot(epochs, history.history['accuracy'],     color=BLUE,  lw=2, label='Train')
    ax1.plot(epochs, history.history['val_accuracy'], color=GREEN, lw=2, ls='--', label='Val')
    ax1.set(title='Accuracy', xlabel='Epoch', ylabel='Accuracy')
    ax1.legend(); ax1.grid(alpha=0.35)
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)

    # Loss
    ax2.set_facecolor(PANEL)
    ax2.plot(epochs, history.history['loss'],     color=BLUE, lw=2, label='Train')
    ax2.plot(epochs, history.history['val_loss'], color=RED,  lw=2, ls='--', label='Val')
    ax2.set(title='Cross-Entropy Loss', xlabel='Epoch', ylabel='Loss')
    ax2.legend(); ax2.grid(alpha=0.35)
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

    plt.suptitle('CNN Training Curves — Fashion-MNIST', fontsize=14,
                 fontweight='bold', color='#1a237e', y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'training_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrix(cm):
    """Plot row-normalized confusion matrix; save to plots/confusion_matrix.png."""
    cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100
    cmap    = mcolors.LinearSegmentedColormap.from_list(
        'custom', ['#ffffff', '#c5cae9', '#3949ab'])

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(BG)
    im = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, label='% of true class', shrink=0.82)

    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha='right', fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    ax.set(xlabel='Predicted Label', ylabel='True Label',
           title='Confusion Matrix (row-normalized, %)')

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            color = 'white' if cm_norm[i, j] > 55 else '#1a237e'
            ax.text(j, i, f'{cm_norm[i,j]:.0f}', ha='center', va='center',
                    fontsize=7.5, color=color,
                    fontweight='bold' if i == j else 'normal')

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")


def plot_model_comparison(majority_acc, knn_acc, cnn_acc):
    """Bar chart comparing all three models; save to plots/model_comparison.png."""
    models = ['Majority\nClass', f'k-NN\n(k=5)', 'CNN\n(ours)']
    accs   = [majority_acc, knn_acc, cnn_acc]
    clrs   = ['#ef9a9a', '#ffe082', '#80cbc4']

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    bars = ax.bar(models, accs, color=clrs, edgecolor='#555', linewidth=0.8, width=0.45)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, acc + 0.012,
                f'{acc:.1%}', ha='center', va='bottom',
                fontsize=13, fontweight='bold', color='#1a237e')

    ax.axhline(0.91, color=BLUE, lw=1.2, ls='--', alpha=0.6, label='Target 91%')
    ax.set(ylabel='Validation Accuracy', ylim=(0, 1.08),
           title='Model Comparison — Validation Accuracy')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.35)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'model_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == '__main__':

    # 1. Load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess()

    # 2. Majority-class baseline
    maj_acc = majority_class_baseline(y_train, y_val)

    # 3. k-NN baseline
    _, knn_acc = knn_baseline(X_train, y_train, X_val, y_val, k=5)

    if TF_AVAILABLE:
        # 4. Train CNN
        cnn_model, history = train_cnn(
            X_train, y_train, X_val, y_val,
            epochs=30, batch_size=64, learning_rate=1e-3
        )

        # 5. Evaluate
        cnn_acc, y_pred, cm = evaluate(cnn_model, X_val, y_val)

        # 6. Generate plots
        print("=" * 60)
        print("STEP 6: Generating Plots")
        print("=" * 60)
        plot_training_curves(history)
        plot_confusion_matrix(cm)
        plot_model_comparison(maj_acc, knn_acc, cnn_acc)
        print()

        # 7. Final summary
        print("=" * 60)
        print("FINAL RESULTS SUMMARY")
        print("=" * 60)
        print(f"  Majority-Class Val Accuracy : {maj_acc:.4f}  ({maj_acc*100:.1f}%)")
        print(f"  k-NN (k=5)  Val Accuracy   : {knn_acc:.4f}  ({knn_acc*100:.2f}%)")
        print(f"  CNN         Val Accuracy   : {cnn_acc:.4f}  ({cnn_acc*100:.2f}%)")
        print(f"  Improvement over k-NN      : +{(cnn_acc - knn_acc)*100:.2f}%")
        print()
        print("  Output files:")
        print("    training_log.csv")
        print("    checkpoints/best_model.keras")
        print("    plots/training_curves.png")
        print("    plots/confusion_matrix.png")
        print("    plots/model_comparison.png")
    else:
        print("\n[INFO] Install TensorFlow to run CNN training:")
        print("       pip install tensorflow")
