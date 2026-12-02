
from pathlib import Path

import joblib
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Пути к файлам
DATA_PATH = Path("data/california_housing.csv")
MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

TARGET = "MedHouseVal"


def create_pipeline(model):
    """Создание конвейера обработки данных и модели."""

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])


def evaluate_model(name, model, X_test, y_test):
    """Оценка качества модели."""

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


def train_models():
    print("Загружаем данные...")

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Разделение на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print(f"Обучающих объектов: {len(X_train)}")
    print(f"Тестовых объектов: {len(X_test)}")

    results = []

    # 1. Базовая модель
    print("\n========== BASELINE ==========")

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    results.append(
        evaluate_model("Baseline", baseline, X_test, y_test)
    )

    # 2. Линейная регрессия
    print("\n========== LINEAR REGRESSION ==========")

    linear_model = create_pipeline(LinearRegression())
    linear_model.fit(X_train, y_train)

    results.append(
        evaluate_model(
            "Linear Regression",
            linear_model,
            X_test,
            y_test
        )
    )

    # Кросс-валидация линейной регрессии
    print("\nКросс-валидация Linear Regression...")

    linear_cv = cross_val_score(
        linear_model,
        X_train,
        y_train,
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    print("Средний RMSE:", round(-linear_cv.mean(), 4))
    print("Стандартное отклонение:", round(linear_cv.std(), 4))

    # 3. Random Forest
    print("\n========== RANDOM FOREST ==========")

    rf_pipeline = create_pipeline(
        RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        )
    )

    # Подбор гиперпараметров
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 20],
        "model__min_samples_leaf": [1, 2]
    }

    print("\nПодбираем лучшие параметры Random Forest...")
    print("Это может занять несколько минут.")

    grid_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\nЛучшие параметры:")
    print(grid_search.best_params_)

    print(
        "\nЛучший результат кросс-валидации RMSE:",
        round(-grid_search.best_score_, 4)
    )

    results.append(
        evaluate_model(
            "Random Forest",
            best_model,
            X_test,
            y_test
        )
    )

    # Сравнение моделей
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="RMSE",
        ascending=True
    )

    print("\n========== СРАВНЕНИЕ МОДЕЛЕЙ ==========")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False
    )

    # Сохранение лучшей модели
    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.joblib"
    )

    print("\nМодель сохранена!")
    print("Файл: models/best_model.joblib")

    # Анализ ошибок лучшей модели
    predictions = best_model.predict(X_test)

    error_analysis = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions,
        "Error": y_test.values - predictions
    })

    error_analysis.to_csv(
        REPORTS_DIR / "error_analysis.csv",
        index=False
    )

    print("Анализ ошибок сохранён!")
    print("Файл: reports/error_analysis.csv")

    print("\nОбучение завершено успешно!")


if __name__ == "__main__":
    train_models()

