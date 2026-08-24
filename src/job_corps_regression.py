import numpy as np
import pandas as pd
import statsmodels.api as sm

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from common import load_job_corps, COVARIATES, OUTPUT_DIR

def rmse(y, y_hat):
    y = np.asarray(y)
    y_hat = np.asarray(y_hat)
    return np.sqrt(np.mean((y - y_hat) ** 2))

def prepare_regression_data():
    data = load_job_corps()
    X = data[COVARIATES]
    y = data["earny3"]

    clean = pd.concat([X, y], axis=1).dropna()
    return clean[COVARIATES], clean["earny3"]

def compare_prediction_models():
    X, y = prepare_regression_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7
    )

    models = {
        "OLS": LinearRegression(),
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 100)))
        ]),
        "Lasso": Pipeline([
            ("scaler", StandardScaler()),
            ("lasso", LassoCV(
                alphas=np.logspace(-3, 3, 100),
                max_iter=10000,
                random_state=7
            ))
        ]),
        "Elastic Net": Pipeline([
            ("scaler", StandardScaler()),
            ("enet", ElasticNetCV(
                alphas=np.logspace(-3, 3, 50),
                l1_ratio=[0.1, 0.5, 0.9],
                max_iter=10000,
                random_state=7
            ))
        ])
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        rows.append({
            "Model": name,
            "Train RMSE": rmse(y_train, model.predict(X_train)),
            "Test RMSE": rmse(y_test, model.predict(X_test))
        })

    return pd.DataFrame(rows)

def treatment_effect_regression():
    X, y = prepare_regression_data()
    X_sm = sm.add_constant(X)
    return sm.OLS(y, X_sm).fit()

def run():
    OUTPUT_DIR.mkdir(exist_ok=True)

    comparison = compare_prediction_models()
    comparison.to_csv(OUTPUT_DIR / "regression_model_comparison_reproduced.csv", index=False)
    print("\nRegression model comparison")
    print(comparison.to_string(index=False))

    model = treatment_effect_regression()
    print("\nAssignment coefficient")
    print(model.params["assignment"])
    print("Standard error")
    print(model.bse["assignment"])
    print("p-value")
    print(model.pvalues["assignment"])

if __name__ == "__main__":
    run()
