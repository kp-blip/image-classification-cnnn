# Image Classification Using Convolutional Neural Networks (CNN)

> A complete deep learning project for automated image classification using CNNs — built with Python, TensorFlow/Keras, and a modern web dashboard.

---

## Project Structure

```
IMAGE CLASSIFICATION WITH CNN/
│
├── dataset/                    # Image dataset (CIFAR-10 auto-downloaded)
│   ├── train/                  # Custom dataset training images
│   └── test/                   # Custom dataset testing images
│
├── src/                        # Python source modules
│   ├── __init__.py
│   ├── data_preprocessing.py   # Module 2: Data loading, augmentation, splitting
│   ├── model.py                # Module 3: CNN architecture
│   ├── train.py                # Module 4: Model training with callbacks
│   ├── evaluate.py             # Module 5: Evaluation, confusion matrix
│   └── predict.py              # Module 6: Single-image prediction
│
├── app/                        # Web dashboard
│   ├── index.html              # Dashboard UI
│   ├── style.css               # Premium dark-theme CSS
│   └── app.js                  # Dashboard logic (upload + inference)
│
├── run.py                      # Main pipeline entry point
└── requirements.txt            # Python dependencies
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python run.py
```

This will:
- Download CIFAR-10 automatically
- Train the CNN for up to 50 epochs (with early stopping)
- Save the best model to `saved_model/cnn_model.h5`
- Generate training plots in `results/`
- Run full evaluation with confusion matrix

### 3. Evaluate Only (model must be trained first)

```bash
python run.py --evaluate
```

### 4. Predict a Single Image

```bash
python run.py --predict path/to/your/image.jpg
```

### 5. Open the Web Dashboard

Simply open `app/index.html` in any modern browser — no server required!

---

## CNN Architecture

```
Input (32x32x3)
       |
  +----+----------------------------+
  |  Conv Block 1                   |
  |  Conv2D(32) -> BN -> Conv2D(32) |
  |  MaxPool(2x2) -> Dropout(25%)   |
  +----+----------------------------+
       |
  +----+----------------------------+
  |  Conv Block 2                   |
  |  Conv2D(64) -> BN -> Conv2D(64) |
  |  MaxPool(2x2) -> Dropout(25%)   |
  +----+----------------------------+
       |
  +----+----------------------------+
  |  Conv Block 3                   |
  |  Conv2D(128) -> BN -> Conv2D(128)|
  |  MaxPool(2x2) -> Dropout(40%)   |
  +----+----------------------------+
       |
  Flatten -> Dense(256, ReLU) -> BN -> Dropout(50%)
          -> Dense(128, ReLU) -> Dropout(30%)
          -> Dense(10, Softmax)
```

---

## CIFAR-10 Classes

| # | Class      | # | Class      |
|---|------------|---|------------|
| 0 | Airplane   | 5 | Dog        |
| 1 | Automobile | 6 | Frog       |
| 2 | Bird       | 7 | Horse      |
| 3 | Cat        | 8 | Ship       |
| 4 | Deer       | 9 | Truck      |

---

## Technologies Used

| Technology       | Purpose                                 |
|------------------|-----------------------------------------|
| Python 3.10+     | Core programming language               |
| TensorFlow 2.x   | Deep learning framework                 |
| Keras            | High-level neural network API           |
| NumPy            | Numerical computations                  |
| Pandas           | Data manipulation                       |
| Matplotlib       | Plotting training curves                |
| Seaborn          | Confusion matrix heatmaps               |
| OpenCV           | Image loading & preprocessing           |
| scikit-learn     | Metrics, confusion matrix, train split  |

---

## Expected Results

| Metric              | Value         |
|---------------------|---------------|
| Test Accuracy       | ~83-87%       |
| Test Loss           | ~0.50-0.60    |
| Training Epochs     | 30-50         |
| Inference Time      | < 50ms/image  |
| Model Parameters    | ~1.2 million  |

---

## Applications

- Medical Image Diagnosis
- Face Recognition
- Vehicle Detection
- Animal Classification
- Security Systems
- Quality Inspection in Manufacturing

---

## Skills Demonstrated

- Deep Learning & CNN Architecture
- Computer Vision
- TensorFlow / Keras
- Python Programming
- Data Preprocessing & Augmentation
- Model Evaluation & Visualisation
- Scientific Computing
