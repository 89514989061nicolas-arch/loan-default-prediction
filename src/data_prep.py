import pandas as pd

from config import (
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)


def main():
    PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_DATA_PATH / "credit_risk_dataset.csv")

    print(f"Исходный размер: {df.shape}")

    df = df.drop_duplicates()
    print(f"После удаления дубликатов: {df.shape}")

    age_outliers = df[df["person_age"] > 100]
    print(f"\nКлиенты старше 100 лет: {len(age_outliers)}")
    print(age_outliers[
        [
            "person_age",
            "person_income",
            "person_emp_length",
            TARGET_COLUMN,
        ]
    ])

    emp_outliers = df[df["person_emp_length"] > 60]
    print(f"\nСтаж работы больше 60 лет: {len(emp_outliers)}")
    print(emp_outliers[
        [
            "person_age",
            "person_emp_length",
            TARGET_COLUMN,
        ]
    ])

    df = df[df["person_age"] <= 100]
    df = df[df["person_emp_length"] <= 60]

    print(f"\nПосле удаления явных выбросов: {df.shape}")

    print("\nРаспределение целевой переменной после очистки:")
    print(df[TARGET_COLUMN].value_counts(normalize=True))

    output_path = PROCESSED_DATA_PATH / "credit_risk_clean.csv"
    df.to_csv(output_path, index=False)

    print(f"\nОчищенные данные сохранены: {output_path}")


if __name__ == "__main__":
    main()
