
# Diabetes Progression Prediction

A machine learning project using regression and classification models to predict diabetes disease progression.

## Dataset

Scikit-learn Diabetes Dataset:
- 442 samples
- 10 input features
- Target: Disease progression score after one year

## Models Used

- Multiple Linear Regression
- Lasso Regression (LassoCV)
- Logistic Regression

## Methodology

- 80/20 train-test split
- Feature scaling using StandardScaler
- 5-fold cross-validation
- Lasso regularization
- Model performance evaluation

## Regression Results

| Model | R² Score | MAE |
|---|---:|---:|
| Multiple Linear Regression | 0.46 | 44.63 |
| Lasso Regression | 0.46 | 44.30 |

## Classification Results

| Metric | Score |
|---|---:|
| Accuracy | 77.5% |
| Precision | 76.8% |
| Recall | 86.0% |
| F1 Score | 81.1% |

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Installation

```bash
pip install pandas scikit-learn
python Diabetes_prediction.py
```

## Limitations

Classification is based on a median progression-score threshold, not a clinical diagnosis. This project is intended for educational and research purposes.
