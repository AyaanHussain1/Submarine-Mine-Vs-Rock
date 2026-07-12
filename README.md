# Sonar Rock vs. Mine Classifier

A machine learning model that classifies sonar signal readings as either a rock or a naval mine, inspired by real-world submarine/sonar detection systems.

## Overview

Distinguishing a naval mine from a harmless rock using sonar return signals is a genuine, historically significant classification problem in defense and maritime applications. This project trains and tunes a classifier on 208 real sonar readings, each represented by 60 frequency-band energy measurements, to predict whether a given signal reflects off a rock (`R`) or a mine (`M`).

## How It Works

1. **Data** — Used a sonar dataset of 208 samples, each with 60 numerical features representing sonar signal energy across different frequency bands, labeled as Rock or Mine (a fairly balanced dataset: 111 mines, 97 rocks).
2. **Baseline Model** — Trained a simple Logistic Regression model first, achieving 83.4% train accuracy but only 76.2% test accuracy — a meaningful gap suggesting the model needed more than a plain linear approach.
3. **Feature Scaling & Dimensionality Reduction** — Standardized all features with `StandardScaler`, then applied **PCA** (Principal Component Analysis) to reduce the 60 original features down to 10 components, capturing the most important signal patterns while reducing noise and overfitting risk.
4. **Class Balancing** — Applied **SMOTE** (Synthetic Minority Oversampling) on the training set to ensure the model doesn't favor the slightly more common class.
5. **Model Tuning** — Trained a **Support Vector Classifier (RBF kernel)**, tuned via `GridSearchCV` across C, gamma, and kernel parameters using 5-fold cross-validation.
6. **Result** — The tuned SVM reached **90.5% test accuracy**, with balanced precision and recall (~0.90–0.91) for both classes — a significant improvement over the linear baseline.
7. **Predictive System** — Included a working example showing how to classify a brand-new sonar reading using the trained pipeline.

## Tech Stack

- **Language:** Python
- **Data Handling:** Pandas, NumPy
- **Modeling:** Scikit-learn (Logistic Regression, SVM, PCA, GridSearchCV, StandardScaler)
- **Class Balancing:** imbalanced-learn (SMOTE)

## Project Structure

```
sonar-rock-vs-mine/
├── main.py           # Data loading, preprocessing, model training & tuning
├── sonar_data.xls    # Sonar signal dataset (208 samples, 60 features)
└── requirements.txt  # Python dependencies
```

## Installation & Usage

```bash
# Clone the repository
git clone https://github.com/AyaanHussain1/sonar-rock-vs-mine.git
cd sonar-rock-vs-mine

# Install dependencies
pip install -r requirements.txt

# Run the training script
python main.py
```

## Results

| Model | Train Accuracy | Test Accuracy |
|---|---|---|
| Logistic Regression (baseline) | 83.4% | 76.2% |
| **SVM (RBF, tuned, PCA + SMOTE)** | 99% | **90.5%** |

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Mine (M) | 0.91 | 0.91 | 0.91 |
| Rock (R) | 0.90 | 0.90 | 0.90 |

## License

This project is licensed under the [MIT License](LICENSE).

## Disclaimer

This project is built for educational and portfolio purposes, using a publicly available sonar signal dataset (UCI Machine Learning Repository).
