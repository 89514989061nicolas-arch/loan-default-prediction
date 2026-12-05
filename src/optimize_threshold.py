import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from config import (
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def calculate_metrics(
    y_true,
    probabilities,
    threshold,
):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "recall": recall_score(y_true, predictions),
        "precision": precision_score(y_true, predictions),
        "f1": f1_score(y_true, predictions),
    }


def main():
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

    model = joblib.load(
        MODELS_PATH / "xgboost_model.joblib"
    )

    val_probabilities = model.predict_proba(X_val)[:, 1]
    test_probabilities = model.predict_proba(X_test)[:, 1]

    thresholds = np.arange(0.05, 0.96, 0.01)

    results = []

    for threshold in thresholds:
        metrics = calculate_metrics(
            y_val,
            val_probabilities,
            threshold,
        )
        results.append(metrics)

    results_df = pd.DataFrame(results)

    best_result = results_df.loc[
        results_df["f1"].idxmax()
    ]

    best_threshold = best_result["threshold"]

    print("Лучший порог на validation:")
    print(best_result)

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        best_threshold,
    )

    print("\nМетрики на test при лучшем пороге:")
    print(test_metrics)

    default_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        0.5,
    )

    print("\nМетрики на test при пороге 0.5:")
    print(default_metrics)

    output_path = MODELS_PATH / "threshold_results.csv"
    results_df.to_csv(output_path, index=False)

    best_path = MODELS_PATH / "best_threshold.json"

    with open(best_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "best_threshold": float(best_threshold),
                "validation_metrics": best_result.to_dict(),
                "test_metrics": test_metrics,
                "default_threshold_metrics": default_metrics,
            },
            file,
            indent=4,
        )

    print(f"\nВсе пороги сохранены: {output_path}")
    print(f"Лучший порог сохранён: {best_path}")


if __name__ == "__main__":
    main()
