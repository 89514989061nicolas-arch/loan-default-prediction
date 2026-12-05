import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from config import (
    FIGURES_PATH,
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def save_confusion_matrix(
    y_true,
    predictions,
    filename,
    title,
):
    matrix = confusion_matrix(y_true, predictions)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-default", "Default"],
        yticklabels=["Non-default", "Default"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / filename,
        dpi=300,
    )
    plt.close()


def main():
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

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

    logistic_model = joblib.load(
        MODELS_PATH / "logistic_regression_baseline.joblib"
    )

    xgboost_model = joblib.load(
        MODELS_PATH / "xgboost_model.joblib"
    )

    with open(
        MODELS_PATH / "best_threshold.json",
        encoding="utf-8",
    ) as file:
        threshold_data = json.load(file)

    best_threshold = threshold_data["best_threshold"]

    logistic_probabilities = logistic_model.predict_proba(
        X_test
    )[:, 1]

    xgboost_probabilities = xgboost_model.predict_proba(
        X_test
    )[:, 1]

    logistic_predictions = (
        logistic_probabilities >= 0.5
    ).astype(int)

    xgboost_predictions = (
        xgboost_probabilities >= best_threshold
    ).astype(int)

    logistic_fpr, logistic_tpr, _ = roc_curve(
        y_test,
        logistic_probabilities,
    )

    xgboost_fpr, xgboost_tpr, _ = roc_curve(
        y_test,
        xgboost_probabilities,
    )

    plt.figure(figsize=(8, 6))
    plt.plot(
        logistic_fpr,
        logistic_tpr,
        label="Logistic Regression",
    )
    plt.plot(
        xgboost_fpr,
        xgboost_tpr,
        label="XGBoost",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / "roc_curves.png",
        dpi=300,
    )
    plt.close()

    logistic_precision, logistic_recall, _ = (
        precision_recall_curve(
            y_test,
            logistic_probabilities,
        )
    )

    xgboost_precision, xgboost_recall, _ = (
        precision_recall_curve(
            y_test,
            xgboost_probabilities,
        )
    )

    plt.figure(figsize=(8, 6))
    plt.plot(
        logistic_recall,
        logistic_precision,
        label="Logistic Regression",
    )
    plt.plot(
        xgboost_recall,
        xgboost_precision,
        label="XGBoost",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / "precision_recall_curves.png",
        dpi=300,
    )
    plt.close()

    save_confusion_matrix(
        y_test,
        logistic_predictions,
        "logistic_regression_confusion_matrix.png",
        "Logistic Regression confusion matrix",
    )

    save_confusion_matrix(
        y_test,
        xgboost_predictions,
        "xgboost_confusion_matrix.png",
        f"XGBoost confusion matrix, threshold = {best_threshold:.2f}",
    )

    report = {
        "best_threshold": best_threshold,
        "logistic_regression": {
            "roc_auc": logistic_model.predict_proba(X_test)[:, 1],
        },
        "xgboost": {
            "best_threshold": best_threshold,
        },
    }

    report_path = MODELS_PATH / "final_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "best_threshold": best_threshold,
            },
            file,
            indent=4,
        )

    print("Отчёт создан.")
    print(f"Порог XGBoost: {best_threshold}")
    print(f"Графики сохранены в: {FIGURES_PATH}")
    print(f"Отчёт сохранён: {report_path}")


if __name__ == "__main__":
    main()
