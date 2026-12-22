# Employee Attrition Prediction & Analytics

An end-to-end machine learning project to predict employee attrition, identify influential workforce characteristics, and generate insights to support HR retention strategies.

## Overview

Employee attrition can increase recruitment costs, disrupt operations, and affect organizational productivity. This project applies machine learning to predict employee turnover and investigate the factors associated with employees leaving an organization.

The analysis combines predictive modeling, hyperparameter optimization, explainable AI, and sensitivity analysis to support data-driven HR decision-making.

## Dataset

**HR Employee Attrition Dataset (`HR_comma_sep.csv`)**

| Description | Value |
|---|---:|
| Initial records | 14,999 |
| Records after duplicate removal | 11,991 |
| Predictors | 9 |
| Target variable | `left` |

The dataset includes employee satisfaction, performance evaluation, workload, tenure, work accidents, promotions, department, and salary.

**Target variable:**
- `0`: Employee stayed
- `1`: Employee left

**Dataset Source:** The dataset is publicly available online. However, the exact origin of the local copy used in this project could not be independently verified. The dataset is therefore not included in this repository because its redistribution permissions have not been confirmed.

## Methodology

1. **Data Cleaning & EDA** – Data inspection, duplicate removal, descriptive statistics, and exploratory analysis.
2. **Preprocessing** – One-Hot Encoding and feature scaling.
3. **Model Development** – Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree, Random Forest, and XGBoost.
4. **Hyperparameter Optimization** – Bayesian Optimization with 5-fold Stratified Cross-Validation.
5. **Model Evaluation** – Accuracy, Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
6. **Explainable AI** – SHAP global importance, summary, dependence, and interaction analysis.
7. **Sensitivity Analysis** – Permutation Feature Importance and Partial Dependence Plots (PDP).

## Model Performance

Performance on the unseen test set:

![Model Performance Comparison](reports/figures/model_comparison.png)

| Model | Accuracy | Precision | Recall | F1-score | PR-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | **0.9850** | 0.9814 | 0.9271 | **0.9535** | **0.9689** |
| Decision Tree | **0.9850** | 0.9840 | 0.9246 | 0.9534 | 0.9462 |
| Random Forest | 0.9846 | 0.9892 | 0.9171 | 0.9518 | 0.9636 |
| KNN | 0.9612 | 0.8605 | 0.9146 | 0.8867 | 0.8989 |
| Gaussian Naive Bayes | 0.7674 | 0.3985 | 0.7889 | 0.5295 | 0.6021 |
| Logistic Regression | 0.8345 | 0.5030 | 0.2136 | 0.2998 | 0.4371 |

**Selected Model: XGBoost**

- F1-score: 0.9535
- ROC-AUC: 0.9845
- PR-AUC: 0.9689

XGBoost achieved the highest F1-score and PR-AUC among the evaluated models.

## Model Interpretability

### SHAP Feature Importance

![SHAP Feature Importance](reports/figures/shap_importance.png)

The global feature importance analysis identifies the most influential predictors of employee attrition.

### SHAP Summary Plot

![SHAP Beeswarm](reports/figures/shap_beeswarm.png)

The SHAP summary plot illustrates how feature values influence model predictions, including the direction and magnitude of their contributions.

### SHAP Feature Interaction

![SHAP Interaction Heatmap](reports/figures/shap_interaction.png)

The interaction analysis examines the strength of interactions between the top five features based on mean absolute SHAP interaction values.

## Sensitivity Analysis

### Partial Dependence Analysis

![Partial Dependence Analysis](reports/figures/partial_dependence.png)

Partial dependence analysis illustrates how changes in individual feature values relate to the model's average predicted attrition probability.

### SHAP Dependence Analysis

Additional dependence plots examine the relationship between individual feature values and their SHAP contributions.

| Feature | Visualization |
|---|---|
| Satisfaction Level | ![Satisfaction Level](reports/figures/shap_dependence_satisfaction_level.png) |
| Time Spent in Company | ![Time Spent in Company](reports/figures/shap_dependence_time_spend_company.png) |
| Number of Projects | ![Number of Projects](reports/figures/shap_dependence_number_project.png) |
| Last Evaluation | ![Last Evaluation](reports/figures/shap_dependence_last_evaluation.png) |
| Average Monthly Hours | ![Average Monthly Hours](reports/figures/shap_dependence_average_monthly_hours.png) |

## Key Findings

- Employee satisfaction is the most influential predictor of attrition.
- Tenure, number of projects, and performance evaluation are also important predictors.
- Lower satisfaction generally contributes to higher predicted attrition risk.
- SHAP interaction analysis identifies satisfaction level and tenure as the strongest interacting feature pair.
- Partial dependence analysis reveals nonlinear patterns in predicted attrition probabilities.

These findings represent predictive associations, not causal relationships.

## Business Implications

The results suggest that predictive analytics can support HR teams in:

- Monitoring employee satisfaction.
- Reviewing workload and project allocation.
- Identifying retention patterns across employee tenure groups.
- Developing data-informed employee retention strategies.

Model predictions should support, not replace, human judgment in HR decision-making.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Optimization:** Scikit-Optimize
- **Explainability:** SHAP
- **Environment:** Google Colab, Jupyter Notebook

employee-attrition-prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── employee_attrition_analysis.ipynb
├── src/
├── models/
├── reports/
│   └── figures/
│       ├── model_comparison.png
│       ├── shap_importance.png
│       ├── shap_beeswarm.png
│       ├── shap_dependence_satisfaction_level.png
│       ├── shap_dependence_time_spend_company.png
│       ├── shap_dependence_number_project.png
│       ├── shap_dependence_last_evaluation.png
│       ├── shap_dependence_average_monthly_hours.png
│       ├── shap_interaction.png
│       └── partial_dependence.png
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/marcelfebrianwijaya/employee-attrition-prediction.git
cd employee-attrition-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the Dataset

Place `HR_comma_sep.csv` inside the `data/raw/` directory.

The dataset is not included in this repository because the redistribution permissions of the original local copy have not been verified.

### 4. Run the Notebook

Open and execute:

`notebooks/employee_attrition_analysis.ipynb`

Run the notebook cells sequentially to reproduce the analysis.

## Limitations

- The analysis uses a single HR dataset, limiting generalizability to other organizations.
- Predictive relationships do not establish causality.
- Further validation is required before applying the model to real-world organizational HR decisions.

## Author

**Marcel Febrian Wijaya**

## AI Assistance

AI tools were used as supporting tools for code debugging, technical discussions, and documentation refinement. All modeling decisions, experimental design, evaluations, and final interpretations were reviewed and validated by the author.
