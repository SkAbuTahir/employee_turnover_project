# Employee Turnover Prediction

A supervised machine learning project that predicts whether an employee will leave a company using Logistic Regression with L1 and L2 regularization.

## Results

| Model | Accuracy |
|-------|----------|
| Baseline Logistic Regression | 85.93% |
| L1 Regularization (Lasso) | **87.04%** |
| L2 Regularization (Ridge) | 85.93% |

Best model: **Lasso (L1)** with **87.04% accuracy** on the test set.

## Dataset Features

15 features including:
- Job Satisfaction, Performance Rating, Work-Life Balance
- Monthly Income, Annual Bonus, Training Hours
- Age, Years at Company, Number of Companies Worked
- Department, Employee Role, Education Level
- Engineered features: Annual Bonus Squared, Bonus × Training Hours Interaction

## Project Structure

```
employee_turnover_project/
├── employee_turnover_project.ipynb   # Main notebook
├── employee_turnover.csv             # Dataset
├── eda_distribution.png              # Class distribution & feature analysis
├── correlation_heatmap.png           # Feature correlation heatmap
├── confusion_matrices.png            # Confusion matrices for all models
└── model_comparison.png              # Accuracy comparison bar chart
```

## What's Inside the Notebook

1. **EDA** — Class distribution, feature distributions by turnover, correlation heatmap
2. **Data Preparation** — Train/test split (80/20)
3. **Model Training** — Baseline, L1 (Lasso), L2 (Ridge) Logistic Regression
4. **Evaluation** — Accuracy, Precision, Recall, F1-score
5. **Visualizations** — Confusion matrices, model accuracy comparison chart

## Why Compare Regularization?

Regularization techniques help reduce overfitting. L1 (Lasso) drives some feature coefficients to zero, effectively performing feature selection — useful when not all features contribute equally. L2 (Ridge) penalizes large coefficients without eliminating them. Comparing both helped identify the best approach for this HR analytics dataset.

## Tech Stack

- Python 3.13
- pandas, scikit-learn, matplotlib, seaborn
- Jupyter Notebook

## How to Run

```bash
git clone https://github.com/SkAbuTahir/employee_turnover_project.git
cd employee_turnover_project
pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook employee_turnover_project.ipynb
```
