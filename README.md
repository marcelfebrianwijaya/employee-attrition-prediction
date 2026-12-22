# Employee Attrition Prediction & Analytics

An end-to-end machine learning project to predict employee attrition and identify key factors associated with employees leaving an organization.

## Project Overview

Employee attrition is a significant challenge for organizations because employee turnover can increase recruitment costs, disrupt operations, and reduce organizational productivity.

This project develops and evaluates multiple machine learning models to predict employee attrition using HR-related data. It also applies model interpretation and sensitivity analysis techniques to identify influential employee characteristics and uncover patterns associated with attrition.

## Objectives

- Develop machine learning models to predict employee attrition.
- Compare model performance using multiple evaluation metrics.
- Optimize model hyperparameters using Bayesian Optimization.
- Interpret model predictions using SHAP.
- Analyze feature sensitivity using permutation analysis and Partial Dependence Plots (PDP).
- Derive insights to support data-informed HR decision-making.

## Dataset

**HR Employee Attrition Dataset**

- Initial records: 14,999
- Records after duplicate removal: 11,991
- Predictors: 9
- Target variable: `left`
  - `0`: Employee stayed
  - `1`: Employee left

The dataset includes employee satisfaction, performance evaluation, number of projects, monthly working hours, tenure, work accidents, promotions, department, and salary category.

## Methodology

1. **Data Cleaning & EDA** – Data inspection, duplicate removal, descriptive statistics, and exploratory analysis.
2. **Data Preprocessing** – One-Hot Encoding and feature scaling.
3. **Model Development** – Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree, Random Forest, and XGBoost.
4. **Hyperparameter Optimization** – Bayesian Optimization with 5-fold Stratified Cross-Validation.
5. **Model Evaluation** – Accuracy, Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
6. **Model Interpretation** – SHAP global importance, summary plots, dependence plots, and interaction analysis.
7. **Sensitivity Analysis** – Feature permutation and Partial Dependence Analysis.

## Model Performance

The optimized models were evaluated on an unseen test set.

| Model | Accuracy | Precision | Recall | F1-score | PR-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | **0.9850** | 0.9814 | 0.9271 | **0.9535** | **0.9689** |
| Decision Tree | 0.9850 | 0.9840 | 0.9246 | 0.9534 | 0.9462 |
| Random Forest | 0.9846 | 0.9892 | 0.9171 | 0.9518 | 0.9636 |
| KNN | 0.9612 | 0.8605 | 0.9146 | 0.8867 | 0.8989 |
| Naive Bayes | 0.7674 | 0.3985 | 0.7889 | 0.5295 | 0.6021 |
| Logistic Regression | 0.8345 | 0.5030 | 0.2136 | 0.2998 | 0.4371 |

**Selected Model: XGBoost**

- F1-score: 0.9535
- ROC-AUC: 0.9845
- PR-AUC: 0.9689

## Key Findings

- Employee satisfaction is the most influential feature in the XGBoost model.
- Employee tenure, number of projects, and performance evaluation are also important predictors.
- Lower satisfaction levels generally contribute positively to attrition predictions.
- Satisfaction level and tenure show the strongest feature interaction.
- Partial dependence analysis reveals nonlinear patterns in predicted attrition probabilities.

## Business Implications

The findings suggest that HR teams could use predictive analytics to identify employees who may be at higher risk of leaving.

Potential applications include:
- Monitoring employee satisfaction.
- Reviewing workload and project allocation.
- Evaluating employee retention patterns across tenure groups.
- Supporting data-informed employee retention strategies.

These findings represent predictive associations, not causal relationships.

## Technologies Used

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- XGBoost
- Scikit-Optimize
- SHAP
- Jupyter Notebook

## Project Structure

```text
employee-attrition-prediction/
├── data/
├── models/
├── notebooks/
│   └── employee_attrition_analysis.ipynb
├── reports/
│   └── figures/
├── src/
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## How to Run

1. Clone this repository.
2. Install the required dependencies.
3. Open the notebook inside the `notebooks/` directory.
4. Run the notebook cells sequentially.

```bash
git clone <repository-url>
cd employee-attrition-prediction
pip install -r requirements.txt
```

## Limitations

- The analysis uses a single HR dataset, so generalization to other organizations requires further validation.
- Predictive relationships do not establish causality.
- Model performance may vary across different employee populations and organizational contexts.

## Author

**Marcel Febrian Wijaya**

## AI Assistance

AI tools were used as supporting tools during project development, including code debugging, documentation refinement, and technical discussions.

All modeling decisions, experimental design, result evaluation, and final interpretations were reviewed and validated by the author.
