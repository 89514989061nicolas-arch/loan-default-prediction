import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from config import (
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    TARGET_COLUMN,
)


st.set_page_config(
    page_title="Credit Risk Scoring",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 Credit Risk Scoring System")
st.markdown(
    "Оценка вероятности дефолта по кредитной заявке "
    "на основе XGBoost."
)

model_path = MODELS_PATH / "xgboost_model.joblib"
threshold_path = MODELS_PATH / "best_threshold.json"

model = joblib.load(model_path)

with open(
    threshold_path,
    encoding="utf-8",
) as file:
    threshold_data = json.load(file)

best_threshold = threshold_data["best_threshold"]

df = pd.read_csv(
    PROCESSED_DATA_PATH / "credit_risk_features.csv"
)

st.sidebar.header("Параметры заявки")

person_age = st.sidebar.slider(
    "Возраст",
    18,
    100,
    30,
)

person_income = st.sidebar.number_input(
    "Годовой доход",
    min_value=0,
    value=50000,
    step=1000,
)

person_home_ownership = st.sidebar.selectbox(
    "Тип жилья",
    sorted(
        df["person_home_ownership"].unique()
    ),
)

person_emp_length = st.sidebar.slider(
    "Стаж работы, лет",
    0.0,
    60.0,
    5.0,
    0.5,
)

loan_intent = st.sidebar.selectbox(
    "Цель кредита",
    sorted(
        df["loan_intent"].unique()
    ),
)

loan_grade = st.sidebar.selectbox(
    "Кредитный рейтинг",
    sorted(
        df["loan_grade"].unique()
    ),
)

loan_amnt = st.sidebar.number_input(
    "Сумма кредита",
    min_value=500,
    value=10000,
    step=500,
)

loan_int_rate = st.sidebar.number_input(
    "Процентная ставка, %",
    min_value=0.0,
    value=10.0,
    step=0.1,
)

loan_percent_income = st.sidebar.slider(
    "Доля дохода на кредит",
    0.0,
    1.0,
    0.2,
    0.01,
)

cb_person_default_on_file = st.sidebar.selectbox(
    "Дефолт в кредитной истории",
    sorted(
        df["cb_person_default_on_file"].unique()
    ),
)

cb_person_cred_hist_length = st.sidebar.slider(
    "Длина кредитной истории, лет",
    0,
    40,
    5,
)

input_data = pd.DataFrame(
    [
        {
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
        }
    ]
)

income_to_loan_ratio = (
    person_income / loan_amnt
)

loan_to_income = (
    loan_amnt / person_income
)

age_x_emp_length = (
    person_age * person_emp_length
)

interest_burden = (
    loan_int_rate * loan_percent_income
)

credit_history_ratio = (
    cb_person_cred_hist_length / person_age
)

is_high_interest = int(
    loan_int_rate
    > df["loan_int_rate"].median()
)

is_high_loan_share = int(
    loan_percent_income
    > df["loan_percent_income"].median()
)

input_data["income_to_loan_ratio"] = (
    income_to_loan_ratio
)

input_data["loan_to_income"] = (
    loan_to_income
)

input_data["age_x_emp_length"] = (
    age_x_emp_length
)

input_data["interest_burden"] = (
    interest_burden
)

input_data["credit_history_ratio"] = (
    credit_history_ratio
)

input_data["is_high_interest"] = (
    is_high_interest
)

input_data["is_high_loan_share"] = (
    is_high_loan_share
)

expected_columns = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
    "income_to_loan_ratio",
    "loan_to_income",
    "age_x_emp_length",
    "interest_burden",
    "credit_history_ratio",
    "is_high_interest",
    "is_high_loan_share",
]

input_data = input_data[expected_columns]

probability = model.predict_proba(
    input_data
)[0, 1]

prediction = int(
    probability >= best_threshold
)

st.subheader("Результат оценки")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Вероятность дефолта",
    f"{probability:.1%}",
)

col2.metric(
    "Порог решения",
    f"{best_threshold:.2f}",
)

col3.metric(
    "Прогноз",
    "Дефолт" if prediction == 1 else "Возврат кредита",
)

if prediction == 1:
    st.error(
        "Высокий риск дефолта. "
        "Рекомендуется дополнительная проверка заявки."
    )
else:
    st.success(
        "Низкий риск дефолта. "
        "Заявка может быть рассмотрена на стандартных условиях."
    )

st.subheader("Введённые данные")

st.dataframe(input_data)

st.subheader("Как читать результат")

st.markdown(
    f"""
- Вероятность дефолта: **{probability:.1%}**
- Порог модели: **{best_threshold:.2f}**
- Если вероятность выше порога, заявка классифицируется как **дефолтная**
- Модель обучена на исторических данных и не заменяет финальное кредитное решение
"""
)
