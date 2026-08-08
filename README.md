# Logistic Regression — Breast Cancer Diagnosis Classification

Classifies breast tumor samples as **malignant** or **benign** from 30 features computed from digitized images of a fine needle aspirate (cell nuclei measurements).

**Algorithm:** Logistic Regression
**Dataset:** [Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset) (569 samples, built into scikit-learn)

## Results

| Metric | Value |
|---|---|
| Accuracy | 98.25% |
| Precision (avg) | 0.98 |
| Recall (avg) | 0.98 |

![Results](screenshots/results.png)

*Left: confusion matrix. Right: ROC curve showing near-perfect separability (AUC close to 1.0).*

## How it works

1. Load the Breast Cancer Wisconsin dataset (30 features, 569 samples, binary labels).
2. Stratified 80/20 train-test split to preserve class balance.
3. Standardize features.
4. Fit `LogisticRegression`.
5. Evaluate with accuracy, precision, recall, F1, confusion matrix, and ROC-AUC.

## Run it

```bash
pip install -r requirements.txt
python logistic_regression.py
```

## Project structure

```
02-logistic-regression-breast-cancer/
├── logistic_regression.py
├── requirements.txt
├── README.md
└── screenshots/
    └── results.png
```
