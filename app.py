import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="RainScope",
    page_icon="🌦️",
    layout="wide"
)

# Завантаження моделі
@st.cache_resource
def load_model():
    path = Path(__file__).parent / "aussie_rain_tree.joblib"
    return joblib.load(path)

aussie_rain = load_model()

model = aussie_rain["model"]
imputer = aussie_rain["imputer"]
scaler = aussie_rain["scaler"]
encoder = aussie_rain["encoder"]

input_cols = aussie_rain["input_cols"]
numeric_cols = aussie_rain["numeric_cols"]
categorical_cols = aussie_rain["categorical_cols"]
encoded_cols = aussie_rain["encoded_cols"]


# Препроцесинг
def preprocess_input(input_data):
    df = pd.DataFrame([input_data], columns=input_cols)

    df[numeric_cols] = df[numeric_cols].astype(float)

    df[numeric_cols] = imputer.transform(df[numeric_cols])
    df[numeric_cols] = scaler.transform(df[numeric_cols])

    encoded = encoder.transform(df[categorical_cols])

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoded_cols,
        index=df.index
    )

    df = pd.concat([df[numeric_cols], encoded_df], axis=1)

    return df[model.feature_names_in_]


# Категорії з навченого енкодера
categories = {
    col: [v for v in values if pd.notna(v)]
    for col, values in zip(
        categorical_cols, encoder.categories_
    )
}


# Заголовок
st.title("🌦️ RainScope")
st.subheader("Australian Weather Predictor")

st.caption("Powered by Machine Learning · Random Forest")

st.write(
    "Explore weather conditions and predict "
    "the probability of rain tomorrow."
)

st.divider()

input_data = {}

with st.form("weather_form"):

    st.subheader("📍 Location")

    input_data["Location"] = st.selectbox(
        "Australian city",
        categories["Location"]
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🌡️ Temperature")

        input_data["MinTemp"] = st.number_input(
            "Minimum temperature (°C)", value=15.0
        )

        input_data["MaxTemp"] = st.number_input(
            "Maximum temperature (°C)", value=25.0
        )

        input_data["Temp9am"] = st.number_input(
            "Temperature at 9 AM (°C)", value=18.0
        )

        input_data["Temp3pm"] = st.number_input(
            "Temperature at 3 PM (°C)", value=23.0
        )

        st.subheader("💧 Humidity")

        input_data["Humidity9am"] = st.slider(
            "Humidity at 9 AM (%)", 0, 100, 70
        )

        input_data["Humidity3pm"] = st.slider(
            "Humidity at 3 PM (%)", 0, 100, 50
        )

        st.subheader("🌧️ Rain and sunshine")

        input_data["Rainfall"] = st.number_input(
            "Rainfall (mm)", min_value=0.0, value=2.0
        )

        input_data["Evaporation"] = st.number_input(
            "Evaporation (mm)", min_value=0.0, value=5.0
        )

        input_data["Sunshine"] = st.slider(
            "Sunshine (hours)", 0.0, 24.0, 7.0
        )

        input_data["RainToday"] = st.radio(
            "Did it rain today?",
            categories["RainToday"],
            horizontal=True
        )

    with col2:

        st.subheader("💨 Wind")

        input_data["WindGustDir"] = st.selectbox(
            "Wind gust direction",
            categories["WindGustDir"]
        )

        input_data["WindGustSpeed"] = st.number_input(
            "Wind gust speed (km/h)",
            min_value=0.0, value=35.0
        )

        input_data["WindDir9am"] = st.selectbox(
            "Wind direction at 9 AM",
            categories["WindDir9am"]
        )

        input_data["WindDir3pm"] = st.selectbox(
            "Wind direction at 3 PM",
            categories["WindDir3pm"]
        )

        input_data["WindSpeed9am"] = st.number_input(
            "Wind speed at 9 AM (km/h)",
            min_value=0.0, value=10.0
        )

        input_data["WindSpeed3pm"] = st.number_input(
            "Wind speed at 3 PM (km/h)",
            min_value=0.0, value=20.0
        )

        st.subheader("🌍 Atmospheric pressure")

        input_data["Pressure9am"] = st.number_input(
            "Pressure at 9 AM (hPa)", value=1015.0
        )

        input_data["Pressure3pm"] = st.number_input(
            "Pressure at 3 PM (hPa)", value=1012.0
        )

        st.subheader("☁️ Cloud cover")

        input_data["Cloud9am"] = st.slider(
            "Cloud cover at 9 AM (oktas)", 0, 8, 4
        )

        input_data["Cloud3pm"] = st.slider(
            "Cloud cover at 3 PM (oktas)", 0, 8, 5
        )

    submitted = st.form_submit_button(
        "Predict tomorrow's weather",
        type="primary",
        use_container_width=True
    )


# Прогнозування
if submitted:

    if input_data["MinTemp"] > input_data["MaxTemp"]:

        st.error(
            "Minimum temperature cannot exceed "
            "maximum temperature."
        )

    else:

        processed_data = preprocess_input(input_data)

        prediction = model.predict(processed_data)[0]

        probabilities = model.predict_proba(processed_data)[0]

        rain_probability = probabilities[
            list(model.classes_).index("Yes")
        ]

        no_rain_probability = probabilities[
            list(model.classes_).index("No")
        ]

        st.divider()
        st.header("Tomorrow's forecast")

        st.write(f"📍 {input_data['Location']}")

        if prediction == "Yes":
            st.info("🌧️ Rain expected")
        else:
            st.success("☀️ No rain expected")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "🌧️ Probability of rain",
                f"{rain_probability:.1%}"
            )
            st.progress(float(rain_probability))

        with col2:
            st.metric(
                "☀️ Probability of no rain",
                f"{no_rain_probability:.1%}"
            )
            st.progress(float(no_rain_probability))

        st.caption(
            "This prediction is based on a trained "
            "machine learning model, not live weather data."
        )

st.divider()

st.caption(
    "RainScope | Data Science Project | Random Forest Classifier"
)