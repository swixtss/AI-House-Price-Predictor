
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


DATA_PATH = "data/california_housing.csv"

TARGET = "MedHouseVal"


def prepare_data():
    # Загружаем датасет
    df = pd.read_csv(DATA_PATH)

    # Удаляем возможные дубликаты
    df = df.drop_duplicates()

    # Разделяем признаки и целевую переменную
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Делим данные на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Создаём конвейер обработки признаков
    preprocessing = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Обучаем обработку только на тренировочных данных
    X_train_processed = preprocessing.fit_transform(X_train)

    # Применяем ту же обработку к тестовым данным
    X_test_processed = preprocessing.transform(X_test)

    print("Подготовка данных завершена!")
    print(f"Обучающая выборка: {X_train_processed.shape}")
    print(f"Тестовая выборка: {X_test_processed.shape}")
    print(f"Количество признаков: {X_train_processed.shape[1]}")

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessing,
        X.columns.tolist()
    )


if __name__ == "__main__":
    prepare_data()

