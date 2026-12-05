import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from config import (
    FIGURES_PATH,
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)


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

    model = joblib.load(
        MODELS_PATH / "xgboost_model.joblib"
    )

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_test_transformed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(
        X_test_transformed
    )

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test_transformed,
        feature_names=feature_names,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / "shap_summary.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test_transformed,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print("SHAP-анализ завершён.")
    print(f"Графики сохранены в: {FIGURES_PATH}")


if __name__ == "__main__":
    main()
