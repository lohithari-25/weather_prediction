import streamlit as st
from weather_predictor import WeatherPredictor
import pandas as pd

st.set_page_config(page_title="Weather Predictor", layout="centered")

st.title("🌤️ Weather Temperature Predictor (Next Hour)")

# Load API key (you can also store this in .env or securely fetch)
API_KEY = "ab266199339e6a732094eac05d775083"

# Initialize predictor and load model
predictor = WeatherPredictor(API_KEY)
predictor.load_model("weather_model.pkl")

# UI inputs
city = st.text_input("Enter city name", "Bengaluru")
country_code = st.text_input("Enter country code (optional)", "IN")

if st.button("Predict Weather"):
    with st.spinner("Fetching data and predicting..."):
        try:
            result = predictor.predict_weather(city, country_code)
            if result:
                st.subheader(f"📍 {result['city']}")
                st.write(f"**Current Temperature:** {result['current_temperature']:.1f}°C")
                st.write(f"**Predicted Next Hour:** {result['predicted_next_temperature']:.1f}°C")
                st.write(f"**Conditions:** {result['current_conditions']}")

                delta = result['predicted_next_temperature'] - result['current_temperature']
                if delta > 0:
                    st.success(f"📈 Expected to warm up by {delta:.1f}°C")
                elif delta < 0:
                    st.info(f"📉 Expected to cool down by {abs(delta):.1f}°C")
                else:
                    st.warning("➡️ Temperature expected to remain stable")
            else:
                st.error("Failed to fetch prediction.")
        except Exception as e:
            st.error(f"Something went wrong: {e}")