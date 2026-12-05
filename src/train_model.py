import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)


NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "income_to_loan_ratio",
    "loan_to_income",
    "age_x_emp_length",
    "interest_burden",
    "credit_history_ratio",
    "is_high_interest",
    "is_high_loan_share",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]


def evaluate_model(
    model,
    X,
    y,
    threshold=0.5,
):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return {
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc": average_precision_score(y, probabilities),
        "recall": recall_score(y, predictions),
        "precision": precision_score(y, predictions),
        "f1": f1_score(y, predictions),
    }


def main():
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        PROCESSED_DATA_PATH / "credit_risk_features.csv"
    )

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    print(f"Train: {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Test: {X_test.shape}")

    print("\nДоля дефолтов:")
    print(f"Train: {y_train.mean():.4f}")
    print(f"Validation: {y_val.mean():.4f}")
    print(f"Test: {y_test.mean():.4f}")

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    train_metrics = evaluate_model(
        model,
        X_train,
        y_train,
    )

    validation_metrics = evaluate_model(
        model,
        X_val,
        y_val,
    )

    test_metrics = evaluate_model(
        model,
        X_test,
        y_test,
    )

    print("\nМетрики Logistic Regression:")
    print(f"Train: {train_metrics}")
    print(f"Validation: {validation_metrics}")
    print(f"Test: {test_metrics}")

    model_path = MODELS_PATH / "logistic_regression_baseline.joblib"
    joblib.dump(model, model_path)

    metrics_path = MODELS_PATH / "baseline_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "train": train_metrics,
                "validation": validation_metrics,
                "test": test_metrics,
            },
            file,
            indent=4,
        )

    print(f"\nМодель сохранена: {model_path}")
    print(f"Метрики сохранены: {metrics_path}")


if __name__ == "__main__":
    main()
