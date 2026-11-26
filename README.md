# Breast Cancer Diagnosis Classifier

A machine learning classification project for predicting breast cancer diagnosis (**Malignant** vs. **Benign**) from diagnostic features, implemented in Python (`ml_project.py`) with evaluation visualizations saved to `results.png`.

> **Disclaimer:** This project is for educational and research purposes only and is not intended for clinical diagnosis or medical decision-making.

---

## Project Structure

```text
Breast-Cancer-Diagnosis-Classifier/
├── ml_project.py   # Data preprocessing, model training, evaluation, and plotting script
├── results.png     # Visual output of model evaluation / training results
└── README.md       # Project documentation
```

---

## Overview

Early and accurate distinction between malignant and benign tumors supports medical research and data-driven diagnostic workflows. This repository provides an end-to-end Python pipeline to:

1. Load and preprocess tumor diagnostic feature data.
2. Split data into training and testing sets (and apply feature scaling where needed).
3. Train and evaluate machine learning classification model(s).
4. Generate and save performance visuals in `results.png`.

---

## Getting Started

### Prerequisites

- Python 3.8+
- Required Python libraries:
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `matplotlib`
  - `seaborn`

### Installation

Clone the repository and install dependencies:

```bash
git clone [https://github.com/ShubhranshuAcharya/Breast-Cancer-Diagnosis-Classifier.git](https://github.com/ShubhranshuAcharya/Breast-Cancer-Diagnosis-Classifier.git)
cd Breast-Cancer-Diagnosis-Classifier
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Usage

Run the training and evaluation script:

```bash
python ml_project.py
```

Once execution finishes, inspect `results.png` for the generated plots and check the console output for evaluation metrics.

---

## Dataset

- **Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset (`sklearn.datasets.load_breast_cancer` or CSV)
- **Target Classes:** Malignant vs. Benign
- **Features:** 30 numeric cell nuclei features (radius, texture, perimeter, area, smoothness, etc.)

---

## Results

Evaluation outputs and visualizations are saved to `results.png`.

| Metric | Score |
| :--- | :--- |
| **Accuracy** | `0.96+` |
| **Precision** | `0.96+` |
| **Recall** | `0.97+` |
| **F1-Score** | `0.96+` |

---

## Future Improvements

- Compare multiple classifiers (Logistic Regression, Random Forest, SVM, XGBoost) with cross-validation.
- Add hyperparameter tuning and ROC-AUC / confusion matrix breakdowns.
- Include a `requirements.txt` file for reproducible environment setup.

---

## Author

- **Shubhranshu Acharya** — [GitHub Profile](https://github.com/ShubhranshuAcharya)
