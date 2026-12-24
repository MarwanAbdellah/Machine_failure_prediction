# 🧠 Machine Failure Prediction - Deep Learning Classifier for Sensor Data

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange.svg)](https://pytorch.org/)
[![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Tuning-blueviolet.svg)](https://optuna.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2.svg)](https://mlflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Machine Failure Prediction** is a deep learning project that builds a binary classifier to predict machine failures from sensor data. It leverages SMOTE to balance an imbalanced dataset, a fully connected PyTorch neural network, Optuna for hyperparameter optimization, and MLflow for experiment tracking.

---

## ✨ Key Features

### 🎯 1. Sensor Data Classification
- Predicts whether a machine will fail (`fail = 1`) or operate normally (`fail = 0`).
- Uses the KaggleHub dataset `umerrtx/machine-failure-prediction-using-sensor-data` with nine sensor features.

### ⚡ 2. SMOTE Data Balancing
- Splits the data first (64% train, 16% validation, 20% test, stratified), then applies SMOTE to the training set only.
- Fits `StandardScaler` on the training set and applies it to validation and test.

### 🔍 3. PyTorch Neural Network
- Fully connected network built with repeated `Linear → BatchNorm → ReLU → Dropout` blocks.
- Final linear output layer handles binary classification with `CrossEntropyLoss` and the Adam optimizer.

### 📊 4. Optuna Hyperparameter Optimization
- Tunes dropout rate, learning rate, number of hidden layers, and number of epochs.
- The best trial is automatically selected to retrain the final model.

### 🧪 5. MLflow Experiment Tracking
- Logs parameters, metrics, and models for every trial.
- The best model is identified based on validation loss. The test set is used only for the final evaluation.

---

## 📈 Results

Test set of 189 real rows, never oversampled and not used for tuning (seed 42):

| Class | Precision | Recall | F1 | Rows |
|---|---|---|---|---|
| No failure (0) | 0.96 | 0.87 | 0.91 | 110 |
| Failure (1) | 0.84 | 0.95 | 0.89 | 79 |

Accuracy: **90.5%**. Over 10 different random splits, accuracy averaged 91.2% (standard deviation 1.8 points) and failure F1 averaged 0.89.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Sensor Data - KaggleHub] --> B[EDA & Visualization]
    B --> C[Train/Validation/Test Split]
    C --> D[SMOTE on Training Set + StandardScaler]
    D --> E[PyTorch Neural Network]
    E --> F[Optuna Hyperparameter Tuning]
    F --> G[Best Model Training]
    G --> H[MLflow Tracking]
    H --> I[Model Evaluation]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Programming Language**: Python 3.11 to 3.13
- **Deep Learning**: PyTorch

### Data & Processing
- **Balancing**: imbalanced-learn (SMOTE)
- **Preprocessing**: scikit-learn (`StandardScaler`, train/test split)
- **Data Access**: KaggleHub

### Experimentation & Tracking
- **Hyperparameter Optimization**: Optuna
- **Experiment Tracking**: MLflow

### Visualization
- **Libraries**: matplotlib, seaborn

---

## 🚀 Getting Started

### Prerequisites
- **uv**: [install uv](https://docs.astral.sh/uv/getting-started/installation/). It downloads Python 3.11 for you if you don't have it.
- **Jupyter**: installed with the dependencies, or use the VS Code notebook interface with the `.venv` kernel

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Machine_failure_prediction.git
cd Machine_failure_prediction
```

### 2. Install Dependencies
```bash
uv sync
```

### 3. Run the Notebook
```bash
uv run jupyter notebook notebooks/main.ipynb
```

---

## 🧪 Testing & Verification

There are no automated tests in this repository. To verify the pipeline:

- Execute the notebook cells sequentially from data loading and EDA through to evaluation.
- Confirm the training set is balanced after SMOTE oversampling.
- Check that MLflow logs the trials and that the best model produces a valid classification report on the test set.

---

## 📁 Project Structure

```text
Machine_failure_prediction/
├── notebooks/
│   └── main.ipynb              # EDA, preprocessing, training, tuning & evaluation
├── pyproject.toml              # Python dependencies
├── uv.lock                     # Exact locked versions
├── .python-version             # Python version uv uses
├── .gitattributes
├── .gitignore
├── LICENSE
└── README.md
```

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
