
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# Пути к файлам проекта
MODEL_PATH = Path("models/best_model.joblib")
COMPARISON_PATH = Path("reports/model_comparison.csv")


# Настройки страницы
st.set_page_config(
    page_title="AI House Price Predictor",
    page_icon="🏠",
    layout="wide"
)


# Заголовок
st.title("🏠 AI House Price Predictor")
st.write(
    "Приложение на основе машинного обучения "
    "для прогнозирования стоимости недвижимости."
)

st.divider()


# Проверяем наличие модели
if not MODEL_PATH.exists():
    st.error(
        "Обученная модель не найдена. "
        "Сначала выполните команду: python src/train.py"
    )
    st.stop()


# Загружаем модель
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


# Левая и правая колонки
left, right = st.columns([1, 1])


with left:
    st.subheader("📋 Характеристики недвижимости")

    with st.form("house_form"):

        median_income = st.number_input(
            "Средний доход жителей района",
            min_value=0.5,
            max_value=15.0,
            value=5.0,
            step=0.1,
            help="Значение в десятках тысяч долларов."
        )

        house_age = st.number_input(
            "Возраст дома (лет)",
            min_value=1.0,
            max_value=52.0,
            value=20.0,
            step=1.0
        )

        average_rooms = st.number_input(
            "Среднее количество комнат",
            min_value=1.0,
            max_value=100.0,
            value=5.0,
            step=0.1
        )

        average_bedrooms = st.number_input(
            "Среднее количество спален",
            min_value=0.5,
            max_value=50.0,
            value=1.0,
            step=0.1
        )

        population = st.number_input(
            "Население района",
            min_value=1.0,
            max_value=50000.0,
            value=1000.0,
            step=100.0
        )

        average_occupancy = st.number_input(
            "Среднее количество жильцов на дом",
            min_value=0.5,
            max_value=1000.0,
            value=3.0,
            step=0.1
        )

        latitude = st.number_input(
            "Широта",
            min_value=32.0,
            max_value=42.5,
            value=34.05,
            step=0.01,
            format="%.2f"
        )

        longitude = st.number_input(
            "Долгота",
            min_value=-125.0,
            max_value=-114.0,
            value=-118.25,
            step=0.01,
            format="%.2f"
        )

        submitted = st.form_submit_button(
            "🔮 Предсказать стоимость",
            use_container_width=True
        )


with right:
    st.subheader("🤖 Результат предсказания")

    if submitted:

        # Подготавливаем входные данные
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

        # Получаем прогноз модели
        prediction = float(model.predict(house_data)[0])

        # Переводим сотни тысяч долларов в доллары
        price = max(0, prediction * 100000)

        st.success("Предсказание успешно выполнено!")

        st.metric(
            label="Предполагаемая стоимость дома",
            value=f"${price:,.2f}"
        )

        st.info(
            "Стоимость рассчитана моделью машинного обучения "
            "на основе введённых характеристик."
        )

    else:
        st.info(
            "Заполните характеристики недвижимости "
            "и нажмите кнопку предсказания."
        )


st.divider()


# Сравнение моделей
st.subheader("📊 Сравнение моделей машинного обучения")

if COMPARISON_PATH.exists():

    comparison = pd.read_csv(COMPARISON_PATH)

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Чем ниже MAE и RMSE, тем меньше ошибка. "
        "Чем ближе R² к 1, тем лучше модель объясняет данные."
    )

else:
    st.warning(
        "Таблица сравнения не найдена. "
        "Запустите обучение моделей."
    )


# Информация о проекте
st.divider()

st.subheader("ℹ️ О проекте")

st.write("""
**AI House Price Predictor** — приложение,
использующее алгоритмы машинного обучения
для прогнозирования стоимости недвижимости.

Технологии:
- Python
- Pandas и NumPy
- Scikit-learn
- Random Forest
- Streamlit
- Joblib

Датасет: California Housing Dataset.
Количество записей: 20 640.
Количество входных характеристик: 8.
""")

st.warning(
    "Важно: это учебная модель, обученная на данных "
    "по Калифорнии. Значения стоимости в исходном датасете "
    "ограничены сверху 500 000 долларов. Прогноз не является "
    "официальной оценкой недвижимости."
)
