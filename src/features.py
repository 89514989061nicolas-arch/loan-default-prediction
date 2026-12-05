import pandas as pd

from config import (
    PROCESSED_DATA_PATH,
    TARGET_COLUMN,
)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["income_to_loan_ratio"] = (
        df["person_income"] / df["loan_amnt"]
    )

    df["loan_to_income"] = (
        df["loan_amnt"] / df["person_income"]
    )

    df["age_x_emp_length"] = (
        df["person_age"] * df["person_emp_length"]
    )

    df["interest_burden"] = (
        df["loan_int_rate"] * df["loan_percent_income"]
    )

    df["credit_history_ratio"] = (
        df["cb_person_cred_hist_length"] / df["person_age"]
    )

    df["is_high_interest"] = (
        df["loan_int_rate"] > df["loan_int_rate"].median()
    ).astype(int)

    df["is_high_loan_share"] = (
        df["loan_percent_income"] > df["loan_percent_income"].median()
    ).astype(int)

    return df


def main():
    input_path = PROCESSED_DATA_PATH / "credit_risk_clean.csv"
    df = pd.read_csv(input_path)

    print(f"Загружено строк: {df.shape[0]}")

    df = create_features(df)

    print("\nНовые признаки:")
    print(df[
        [
            "income_to_loan_ratio",
            "loan_to_income",
            "age_x_emp_length",
            "interest_burden",
            "credit_history_ratio",
            "is_high_interest",
            "is_high_loan_share",
        ]
    ].describe())

    print("\nПропуски в новых признаках:")
    print(df.isnull().sum())

    output_path = PROCESSED_DATA_PATH / "credit_risk_features.csv"
    df.to_csv(output_path, index=False)

    print(f"\nДанные с признаками сохранены: {output_path}")
    print(f"Целевая переменная: {TARGET_COLUMN}")


if __name__ == "__main__":
    main()
