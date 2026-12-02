
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Настройки проекта
DATA_PATH = Path("data/california_housing.csv")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)


def analyze_data():
    print("Загружаем датасет...")

    df = pd.read_csv(DATA_PATH)

    # Общая информация
    print("\n========== ОБЩАЯ ИНФОРМАЦИЯ ==========")
    print(f"Количество строк: {df.shape[0]}")
    print(f"Количество столбцов: {df.shape[1]}")

    print("\nТипы данных:")
    print(df.dtypes)

    # Статистический анализ
    print("\n========== СТАТИСТИКА ==========")
    print(df.describe().round(2))

    # Проверка пропусков
    print("\n========== ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ ==========")
    print(df.isnull().sum())

    # Проверка дубликатов
    print("\nКоличество дубликатов:", df.duplicated().sum())

    # График 1: распределение стоимости недвижимости
    plt.figure(figsize=(10, 6))
    sns.histplot(df["MedHouseVal"], bins=40, kde=True)
    plt.title("Distribution of House Prices")
    plt.xlabel("House price (hundreds of thousands of dollars)")
    plt.ylabel("Number of houses")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "price_distribution.png", dpi=150)
    plt.close()

    # График 2: зависимость цены от дохода
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df.sample(3000, random_state=42),
        x="MedInc",
        y="MedHouseVal",
        alpha=0.4
    )
    plt.title("House Price vs Median Income")
    plt.xlabel("Median income")
    plt.ylabel("House price (hundreds of thousands of dollars)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "price_vs_income.png", dpi=150)
    plt.close()

    # График 3: корреляционная матрица
    plt.figure(figsize=(11, 8))
    sns.heatmap(
        df.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "correlation_matrix.png", dpi=150)
    plt.close()

    print("\nАнализ завершён!")
    print("Графики сохранены в папке reports:")
    print("- price_distribution.png")
    print("- price_vs_income.png")
    print("- correlation_matrix.png")


if __name__ == "__main__":
    analyze_data()

