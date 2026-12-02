
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/best_model.joblib")


def test_model_exists():
    assert MODEL_PATH.exists(), "Файл модели не найден"


def test_model_can_load():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    test_data = pd.DataFrame([{
        "MedInc": 5.0,
        "HouseAge": 20.0,
        "AveRooms": 5.0,
        "AveBedrms": 1.0,
        "Population": 1000.0,
        "AveOccup": 3.0,
        "Latitude": 34.05,
        "Longitude": -118.25
    }])

    prediction = model.predict(test_data)

    assert len(prediction) == 1
    assert prediction[0] > 0
    assert prediction[0] <= 5.0


def test_model_returns_number():
    model = joblib.load(MODEL_PATH)

    test_data = pd.DataFrame([{
        "MedInc": 5.0,
        "HouseAge": 20.0,
        "AveRooms": 5.0,
        "AveBedrms": 1.0,
        "Population": 1000.0,
        "AveOccup": 3.0,
        "Latitude": 34.05,
        "Longitude": -118.25
    }])

    prediction = model.predict(test_data)[0]

    assert isinstance(prediction, float)
