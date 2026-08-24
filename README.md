# Topics in Econometrics and Data Science — Python Portfolio

This repository is a cleaned portfolio reconstruction of work from **MW122: Topics in Econometrics and Data Science (WiSe 2025/26)**.

The original term paper was completed as **group coursework**. This repository does not claim sole authorship of the original assignment; student identifiers and other students' personal information have been removed from the portfolio version.

The project combines statistical simulation, hypothesis testing, applied econometrics, prediction, and machine-learning classification in Python.

## Project Components

### 1. Random-Walk Simulation

A Gaussian random walk is implemented with NumPy:

```text
x_(t+1) = x_t + epsilon_t
epsilon_t ~ N(0,1)
```

The analysis includes:

- reproducible simulation,
- descriptive statistics,
- visualization,
- repeated Monte Carlo simulation,
- distribution of random-walk sample means.

### 2. Hypothesis Testing and Simulation

The project demonstrates:

- binomial simulation,
- asymptotic confidence intervals,
- confidence intervals for a normal variance,
- chi-square hypothesis testing,
- simulation-based assessment of test size,
- simulation-based statistical power.

In the original notebook, a nominal 5% variance test had an empirical rejection probability of approximately **5.1%** under the null, while the power exercise reported approximately **99.8%** rejection when the null variance was false.

### 3. Job Corps Earnings Prediction

The Job Corps application uses 29 baseline covariates to predict third-year weekly earnings.

Models compared:

- Ordinary Least Squares
- Ridge regression
- Lasso
- Elastic Net

Original notebook results:

| Model | Train RMSE | Test RMSE |
|---|---:|---:|
| OLS | 153.063 | 150.523 |
| Ridge | 153.101 | 150.498 |
| Lasso | 153.146 | **150.461** |
| Elastic Net | 153.144 | 150.466 |

Lasso achieved the lowest test RMSE, although differences across the four models were small.

### 4. Treatment-Effect Regression

A full-sample OLS regression is estimated for third-year earnings using treatment assignment and baseline covariates.

The original notebook estimated the coefficient on randomized Job Corps assignment at approximately:

```text
Coefficient: 14.22
Standard error: 3.26
t-statistic: 4.36
p-value: < 0.001
95% CI: approximately [7.82, 20.62]
```

Because assignment is randomized, the original coursework interprets the assignment coefficient causally under the random-assignment design.

### 5. Health Classification

The classification exercise predicts whether health at 30 months is reported as excellent.

Models compared:

| Model | Test Accuracy | Test Error |
|---|---:|---:|
| Logistic Regression | **0.6461** | 0.3539 |
| Linear SVM | 0.6450 | 0.3550 |
| Polynomial SVM | 0.6423 | 0.3577 |
| RBF SVM | 0.6402 | 0.3598 |
| Random Forest | 0.6353 | 0.3647 |
| kNN (k=15) | 0.6082 | 0.3918 |

The simpler logistic model slightly outperformed the more complex classifiers in the original notebook.

The best random-forest specification used:

```text
500 trees
maximum depth = 10
max_features = sqrt
```

The most important random-forest features in the original analysis included baseline health, household size, age, parental education, own education, and prior earnings.

## Repository Structure

```text
econometrics-data-science-python/
│
├── README.md
├── requirements.txt
├── run_all.py
├── .gitignore
│
├── src/
│   ├── common.py
│   ├── simulations.py
│   ├── hypothesis_tests.py
│   ├── job_corps_regression.py
│   └── job_corps_classification.py
│
├── notebooks/
│   └── portfolio_analysis.ipynb
│
├── data/
│   ├── README.md
│   └── dataJC.csv        # local copy; ignored by Git by default
│
├── outputs/
│   ├── regression_model_comparison.csv
│   ├── classification_model_comparison.csv
│   └── random_forest_feature_importance.csv
│
└── figures/
    ├── regression_rmse_comparison.png
    └── classification_accuracy_comparison.png
```

## Running the Project

Create a virtual environment and install the packages:

```bash
pip install -r requirements.txt
```

Place `dataJC.csv` inside the `data/` folder if it is not already there.

Run the full workflow:

```bash
python run_all.py
```

The classification grid search, especially the nonlinear SVM specifications, can take some time.

## Data Note

The supplied Job Corps dataset contains **9,240 observations and 46 variables**.

The data file is included in the downloadable local project package for reproducibility, but `.gitignore` excludes it from Git by default. This avoids accidentally redistributing course-provided data before its redistribution terms are confirmed.

If you confirm that the dataset can be publicly redistributed, remove the corresponding line from `.gitignore` and add the file deliberately.

## Important Coding Note

The classification outcome follows the coding used in the original notebook:

```python
(data["health30"] == 1).astype(int)
```

As a consequence, missing `health30` values evaluate to `False` and are coded as 0. This behavior is preserved here rather than silently changing the original coursework specification.

## Skills Demonstrated

- Python
- NumPy
- pandas
- SciPy
- statsmodels
- scikit-learn
- Monte Carlo simulation
- Hypothesis testing
- Confidence intervals
- OLS
- Ridge
- Lasso
- Elastic Net
- Logistic regression
- Support Vector Machines
- k-Nearest Neighbors
- Random Forests
- Hyperparameter tuning
- Out-of-sample model evaluation
- Feature importance
- Causal interpretation under randomized assignment

## Academic Context

This is a portfolio reconstruction of graduate group coursework. It is intended to demonstrate applied econometrics and data-science skills while avoiding publication of student identifiers or the complete original assignment document.

## Author Portfolio

Monjur Morshed  
M.Sc. Economics  
Heinrich Heine University Düsseldorf
