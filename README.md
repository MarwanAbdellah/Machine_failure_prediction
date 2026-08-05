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
- Applies SMOTE oversampling to remove class imbalance before training.
- Uses `StandardScaler` to normalize features and an 80/20 train-test split.

### 🔍 3. PyTorch Neural Network
- Fully connected network built with repeated `Linear → BatchNorm → ReLU → Dropout` blocks.
- Final linear output layer handles binary classification with `CrossEntropyLoss` and the Adam optimizer.

### 📊 4. Optuna Hyperparameter Optimization
- Tunes dropout rate, learning rate, number of hidden layers, and number of epochs.
- The best trial is automatically selected to retrain the final model.

### 🧪 5. MLflow Experiment Tracking
- Logs parameters, metrics, and models for every trial.
- The best model is identified based on validation loss.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Sensor Data - KaggleHub] --> B[EDA & Visualization]
    B --> C[SMOTE Oversampling]
    C --> D[StandardScaler + Train/Test Split]
    D --> E[PyTorch Neural Network]
    E --> F[Optuna Hyperparameter Tuning]
    F --> G[Best Model Training]
    G --> H[MLflow Tracking]
    H --> I[Model Evaluation]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Programming Language**: Python ≥ 3.11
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
- **Python**: 3.11 or later
- **Jupyter**: Jupyter Notebook or VS Code notebook interface

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Machine_failure_prediction.git
cd Machine_failure_prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Notebook
```bash
jupyter notebook notebooks/main.ipynb
```

---

## 🧪 Testing & Verification

There are no automated tests in this repository. To verify the pipeline:

- Execute the notebook cells sequentially from data loading and EDA through to evaluation.
- Confirm the class imbalance is resolved after SMOTE oversampling.
- Check that MLflow logs the trials and that the best model produces a valid classification report on the test set.

---

## 📁 Project Structure

```text
Machine_failure_prediction/
├── notebooks/
│   └── main.ipynb              # EDA, preprocessing, training, tuning & evaluation
├── requirements.txt            # Python dependencies
├── .gitattributes
├── .gitignore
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
