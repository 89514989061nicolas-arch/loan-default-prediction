import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import FIGURES_PATH, RAW_DATA_PATH, TARGET_COLUMN


def main():
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_DATA_PATH / "credit_risk_dataset.csv")

    print(f"Размер датасета: {df.shape}")
    print("\nПропуски:")
    print(df.isnull().sum())

    print("\nРаспределение целевой переменной:")
    print(df[TARGET_COLUMN].value_counts(normalize=True))

    numeric_features = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
    ]

    for feature in numeric_features:
        plt.figure(figsize=(8, 4))
        sns.histplot(
            data=df,
            x=feature,
            hue=TARGET_COLUMN,
            kde=True,
            bins=40,
            palette="Set2",
        )
        plt.title(f"Distribution of {feature}")
        plt.tight_layout()
        plt.savefig(
            FIGURES_PATH / f"{feature}_distribution.png",
            dpi=300,
        )
        plt.close()

    categorical_features = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    ]

    for feature in categorical_features:
        plt.figure(figsize=(10, 5))
        sns.countplot(
            data=df,
            x=feature,
            hue=TARGET_COLUMN,
            palette="Set2",
        )
        plt.title(f"{feature} by loan status")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(
            FIGURES_PATH / f"{feature}_by_loan_status.png",
            dpi=300,
        )
        plt.close()

    plt.figure(figsize=(10, 8))
    correlation_matrix = df[numeric_features + [TARGET_COLUMN]].corr()
    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True,
    )
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / "correlation_matrix.png",
        dpi=300,
    )
    plt.close()

    print(
        "\nГрафики сохранены в:"
        f"\n{FIGURES_PATH}"
    )


if __name__ == "__main__":
    main()
