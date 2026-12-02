
from sklearn.datasets import fetch_california_housing
import pandas as pd
from pathlib import Path

# Путь к папке с данными
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

print("Загружаем датасет недвижимости...")

# Загружаем настоящий датасет
housing = fetch_california_housing(as_frame=True)

# Объединяем признаки и целевую переменную
df = housing.frame

# Сохраняем данные в CSV
file_path = DATA_DIR / "california_housing.csv"
df.to_csv(file_path, index=False)

print("\nДатасет успешно загружен!")
print(f"Количество записей: {len(df)}")
print(f"Количество столбцов: {len(df.columns)}")
print(f"\nНазвания столбцов:\n{list(df.columns)}")
print(f"\nПервые 5 строк:\n{df.head()}")
print(f"\nФайл сохранён: {file_path}")
