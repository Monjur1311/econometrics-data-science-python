import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from common import load_job_corps, COVARIATES, OUTPUT_DIR

def prepare_classification_data():
    data = load_job_corps()
    X = data[COVARIATES].copy()

    # Preserve the original notebook specification exactly:
    # missing health30 compares False to == 1 and is therefore coded as 0.
    y = (data["health30"] == 1).astype(int).rename("Y_class")

    clean = pd.concat([X, y], axis=1).dropna()
    X = clean[COVARIATES]
    y = clean["Y_class"]

    return train_test_split(
        X, y, test_size=0.2, random_state=7
    )

def best_logistic(X_train, X_test, y_train, y_test):
    rows = []
    for C in [0.01, 0.1, 1, 10, 100]:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("logit", LogisticRegression(C=C, solver="lbfgs", max_iter=2000))
        ])
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        rows.append((C, acc))
    return max(rows, key=lambda x: x[1])

def svm_search(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rows = []

    for C in [0.1, 1, 10]:
        model = LinearSVC(C=C, max_iter=10000)
        model.fit(X_train_s, y_train)
        acc = accuracy_score(y_test, model.predict(X_test_s))
        rows.append(["Linear", C, None, None, None, acc])

    for C in [0.1, 1, 10]:
        for gamma in ["scale", 0.01, 0.1, 1]:
            model = SVC(kernel="rbf", C=C, gamma=gamma)
            model.fit(X_train_s, y_train)
            acc = accuracy_score(y_test, model.predict(X_test_s))
            rows.append(["RBF", C, gamma, None, None, acc])

    for degree in [2, 3, 4]:
        for C in [0.1, 1, 10]:
            for coef0 in [0.0, 1.0, 5.0]:
                model = SVC(
                    kernel="poly", degree=degree, C=C,
                    gamma="scale", coef0=coef0
                )
                model.fit(X_train_s, y_train)
                acc = accuracy_score(y_test, model.predict(X_test_s))
                rows.append(["Poly", C, "scale", degree, coef0, acc])

    return pd.DataFrame(
        rows,
        columns=["Kernel", "C", "gamma", "degree", "coef0", "Test Accuracy"]
    )

def knn_search(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rows = []
    for k in [1, 3, 5, 7, 9, 15, 25]:
        for weights in ["uniform", "distance"]:
            model = KNeighborsClassifier(n_neighbors=k, weights=weights)
            model.fit(X_train_s, y_train)
            acc = accuracy_score(y_test, model.predict(X_test_s))
            rows.append([k, weights, acc])

    return pd.DataFrame(rows, columns=["k", "weights", "Test Accuracy"])

def random_forest_search(X_train, X_test, y_train, y_test):
    rows = []

    for n in [200, 500]:
        for depth in [None, 10, 20]:
            for max_features in ["sqrt", "log2"]:
                model = RandomForestClassifier(
                    n_estimators=n,
                    max_depth=depth,
                    max_features=max_features,
                    random_state=7,
                    n_jobs=-1
                )
                model.fit(X_train, y_train)
                acc = accuracy_score(y_test, model.predict(X_test))
                rows.append([n, depth, max_features, acc])

    results = pd.DataFrame(
        rows,
        columns=["n_estimators", "max_depth", "max_features", "Test Accuracy"]
    ).sort_values("Test Accuracy", ascending=False)

    best = results.iloc[0]
    best_model = RandomForestClassifier(
        n_estimators=int(best["n_estimators"]),
        max_depth=None if pd.isna(best["max_depth"]) else int(best["max_depth"]),
        max_features=best["max_features"],
        random_state=7,
        n_jobs=-1
    )
    best_model.fit(X_train, y_train)

    importance = pd.Series(
        best_model.feature_importances_,
        index=X_train.columns,
        name="Importance"
    ).sort_values(ascending=False)

    return results, importance

def run():
    OUTPUT_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = prepare_classification_data()

    logit_C, logit_acc = best_logistic(X_train, X_test, y_train, y_test)

    svm = svm_search(X_train, X_test, y_train, y_test)
    knn = knn_search(X_train, X_test, y_train, y_test)
    rf, importance = random_forest_search(X_train, X_test, y_train, y_test)

    summary = pd.DataFrame([
        ["Logistic Regression", logit_acc],
        ["Linear SVM", svm.loc[svm["Kernel"] == "Linear", "Test Accuracy"].max()],
        ["Polynomial SVM", svm.loc[svm["Kernel"] == "Poly", "Test Accuracy"].max()],
        ["RBF SVM", svm.loc[svm["Kernel"] == "RBF", "Test Accuracy"].max()],
        ["Random Forest", rf["Test Accuracy"].max()],
        ["kNN", knn["Test Accuracy"].max()],
    ], columns=["Model", "Test Accuracy"])

    summary["Test Error"] = 1 - summary["Test Accuracy"]
    summary = summary.sort_values("Test Accuracy", ascending=False)

    summary.to_csv(
        OUTPUT_DIR / "classification_model_comparison_reproduced.csv",
        index=False
    )
    importance.to_csv(
        OUTPUT_DIR / "random_forest_feature_importance_reproduced.csv",
        header=True
    )

    print("\nClassification model comparison")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    run()
