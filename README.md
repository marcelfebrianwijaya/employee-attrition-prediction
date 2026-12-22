# Employee Attrition Prediction & Analytics

An end-to-end machine learning project for predicting employee attrition, identifying key workforce risk factors, and generating actionable insights to support data-driven HR retention strategies.

## Project Overview

Employee attrition is a significant challenge for organizations because employee turnover can increase recruitment costs, disrupt operations, and reduce organizational productivity.

This project aims to develop machine learning models to predict employee attrition and analyze the factors associated with employees leaving an organization.

Beyond predictive performance, this project emphasizes model interpretability and the translation of analytical results into actionable HR insights.

## Objectives

- Develop machine learning models to predict employee attrition.
- Identify the most influential factors associated with employee turnover.
- Compare different classification algorithms.
- Evaluate model performance using appropriate classification metrics.
- Apply explainable AI techniques to interpret model predictions.
- Translate analytical findings into practical HR retention insights.

## Dataset

The project uses an employee attrition dataset containing employee satisfaction, performance evaluation, workload, tenure, promotion history, department, and salary information.

**Target variable:** `left`

- `0`: Employee stays.
- `1`: Employee leaves.

*Dataset source and attribution will be documented here.*

## Methodology

1. Data understanding and exploratory data analysis.
2. Data preprocessing and feature engineering.
3. Baseline model development.
4. Machine learning model benchmarking.
5. Hyperparameter optimization.
6. Model evaluation and comparison.
7. Model explainability using SHAP.
8. Business insights and HR recommendations.

## Machine Learning Models

Models will be evaluated across several algorithm families:

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost

## Evaluation Metrics

Model performance will be assessed using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

## Explainable AI

SHAP (SHapley Additive exPlanations) will be used to investigate feature contributions and understand the factors influencing employee attrition predictions.

## Project Structure

```text
employee-attrition-prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
├── models/
├── reports/
│   └── figures/
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/marcelfebrianwijaya/employee-attrition-prediction.git
cd employee-attrition-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Results

Model performance, feature importance, explainability analysis, and business insights will be documented after the experiments are completed.

## License

This project is licensed under the MIT License.
