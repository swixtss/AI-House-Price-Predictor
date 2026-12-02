
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/best_model.joblib")


def predict_house_price(
    median_income,
    house_age,
    average_rooms,
    average_bedrooms,
    population,
    average_occupancy,
    latitude,
    longitude
):
    # Проверяем наличие обученной модели
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Модель не найдена. Сначала запустите python src/train.py"
        )

    # Загружаем обученную модель
    model = joblib.load(MODEL_PATH)

    # Формируем данные для предсказания
    house_data = pd.DataFrame([{
        "MedInc": median_income,
        "HouseAge": house_age,
        "AveRooms": average_rooms,
        "AveBedrms": average_bedrooms,
        "Population": population,
        "AveOccup": average_occupancy,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    # Получаем предсказание
    prediction = model.predict(house_data)[0]

    # MedHouseVal измеряется в сотнях тысяч долларов
    price_dollars = prediction * 100000

    return max(0, price_dollars)


if __name__ == "__main__":
    price = predict_house_price(
        median_income=5.0,
        house_age=20,
        average_rooms=5.0,
        average_bedrooms=1.0,
        population=1000,
        average_occupancy=3.0,
        latitude=34.05,
        longitude=-118.25
    )

    print(f"\nПредсказанная стоимость дома: ${price:,.2f}")
