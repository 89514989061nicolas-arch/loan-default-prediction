# Loan Default Prediction — Credit Risk Scoring System

ML-система для оценки риска дефолта по кредитной заявке.

Проект прогнозирует вероятность дефолта клиента на основе данных о доходе, кредитной истории, параметрах кредита и финансовой нагрузке.

## Цель проекта

Построить модель кредитного скоринга, которая:

- прогнозирует вероятность дефолта;
- помогает выделить заявки с высоким риском;
- поддерживает принятие решения о дополнительной проверке клиента;
- демонстрирует полный ML-пайплайн: от EDA до Streamlit-демо.

## Датасет

Используется датасет **Credit Risk Dataset**.

Целевая переменная:

- `loan_status = 0` — кредит возвращён;
- `loan_status = 1` — дефолт.

Исходный размер датасета: 32 581 строка, 12 признаков.

## Структура проекта

```text
.
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── reports/
│   └── figures/
├── src/
│   ├── config.py
│   ├── eda.py
│   ├── eda_visual.py
│   ├── data_prep.py
│   ├── features.py
│   ├── train_model.py
│   ├── train_xgboost.py
│   ├── optimize_threshold.py
│   └── interpret_model.py
├── requirements.txt
└── README.md
```

## Основные этапы

1. Загрузка и первичный EDA.
2. Удаление дубликатов и явных выбросов.
3. Создание финансовых признаков.
4. Разделение на train, validation и test.
5. Обучение Logistic Regression baseline.
6. Обучение XGBoost.
7. Подбор порога классификации.
8. Оценка качества моделей.
9. Интерпретация через SHAP.
10. Создание Streamlit-демо.

## Обработка данных

- Удалено 165 дубликатов.
- Удалены 5 записей с возрастом более 100 лет.
- Удалены 2 записи со стажем работы более 60 лет.
- Итоговый размер после очистки: 31 522 строки.
- Пропуски в `person_emp_length` и `loan_int_rate` заполняются медианой внутри train.
- Категориальные признаки кодируются через One-Hot Encoding.

## Созданные признаки

- `income_to_loan_ratio`
- `loan_to_income`
- `age_x_emp_length`
- `interest_burden`
- `credit_history_ratio`
- `is_high_interest`
- `is_high_loan_share`

## Разделение данных

Данные разделены стратифицированно:

- Train: 70%
- Validation: 15%
- Test: 15%

Доля дефолтов во всех выборках составляет около 21.6%.

## Результаты моделей

### Logistic Regression baseline

| Метрика | Test |
|---|---:|
| ROC-AUC | 0.8847 |
| PR-AUC | 0.7482 |
| Recall | 0.7894 |
| Precision | 0.5636 |
| F1 | 0.6577 |

### XGBoost

| Метрика | Test |
|---|---:|
| ROC-AUC | 0.9494 |
| PR-AUC | 0.9079 |
| Recall | 0.7356 |
| Precision | 0.9703 |
| F1 | 0.8368 |

## Порог классификации

Лучший порог на validation: **0.46**.

При этом пороге на test:

- Recall: 0.7356
- Precision: 0.9703
- F1: 0.8368

Модель находит около 73.6% реальных дефолтов, при этом почти 97% её дефолтных прогнозов верны.

## Интерпретация

Для объяснения прогнозов используется SHAP.

Графики сохранены в:

```text
reports/figures/shap_summary.png
reports/figures/shap_feature_importance.png
```

## Запуск проекта

### 1. Создание виртуального окружения

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 3. Запуск EDA

```bash
PYTHONPATH=src python src/eda.py
```

### 4. Визуальный EDA

```bash
PYTHONPATH=src python src/eda_visual.py
```

### 5. Очистка данных

```bash
PYTHONPATH=src python src/data_prep.py
```

### 6. Создание признаков

```bash
PYTHONPATH=src python src/features.py
```

### 7. Обучение baseline

```bash
PYTHONPATH=src python src/train_model.py
```

### 8. Обучение XGBoost

```bash
PYTHONPATH=src python src/train_xgboost.py
```

### 9. Подбор порога

```bash
PYTHONPATH=src python src/optimize_threshold.py
```

### 10. SHAP-интерпретация

```bash
PYTHONPATH=src python src/interpret_model.py
```

### 11. Создание отчётов

```bash
PYTHONPATH=src python src/build_report.py
```

### 12. Запуск Streamlit

```bash
PYTHONPATH=src streamlit run app/streamlit_app.py
```

Приложение будет доступно по адресу:

```text
http://localhost:8501
```

## Как пользоваться демо

В боковой панели задаются параметры заявки:

- возраст;
- доход;
- тип жилья;
- стаж работы;
- цель кредита;
- кредитный рейтинг;
- сумма кредита;
- процентная ставка;
- доля дохода на кредит;
- наличие дефолта в кредитной истории;
- длина кредитной истории.

Приложение возвращает:

- вероятность дефолта;
- используемый порог;
- прогноз: дефолт или возврат кредита;
- рекомендацию по дальнейшей проверке заявки.

## Важное ограничение

Модель является инструментом поддержки решения, а не полной заменой кредитного андеррайтинга. Финальное решение должно учитывать регуляторные требования, бизнес-правила, данные бюро кредитных историй и дополнительные проверки клиента.

## API

The project includes a FastAPI service for credit risk scoring.

### Run the API

```bash
uvicorn app.api:app --reload
```

### Swagger UI

```text
http://127.0.0.1:8000/docs
```

### Endpoints

- `GET /` — API information
- `GET /health` — health check
- `POST /predict` — predict default probability


## Tests

Run tests with:

```bash
pytest -v
```

## CI/CD

GitHub Actions automatically runs tests on every push and pull request to the `main` branch.

Workflow file:

```text
.github/workflows/tests.yml
```
