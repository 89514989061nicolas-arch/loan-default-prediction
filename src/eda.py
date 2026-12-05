import pandas as pd

from config import RAW_DATA_PATH, TARGET_COLUMN


def main():
    df = pd.read_csv(RAW_DATA_PATH / "credit_risk_dataset.csv")

    print(f"Размер датасета: {df.shape}")
    print("\nПервые строки:")
    print(df.head())

    print("\nТипы данных:")
    print(df.dtypes)

    print("\nПропуски:")
    print(df.isnull().sum())

    print("\nРаспределение целевой переменной:")
    print(df[TARGET_COLUMN].value_counts(normalize=True))

    print("\nОписательная статистика:")
    print(df.describe())


if __name__ == "__main__":
    main()
