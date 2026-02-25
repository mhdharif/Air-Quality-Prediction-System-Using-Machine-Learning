import streamlit as st
import numpy as np
import pickle

# -------------------------------
# Load Models
# -------------------------------
knn_model = pickle.load(open('knn_model.sav', 'rb'))
scale_model = pickle.load(open('scale_model.sav', 'rb'))
ohe_city = pickle.load(open('ohe_city.sav', 'rb'))
label_enco = pickle.load(open('label_enco.sav', 'rb'))

# -------------------------------
# App Title
# -------------------------------
st.set_page_config(page_title="Air Quality Prediction", layout="centered")
st.title("🌍 Air Quality Prediction System")
st.write("Predict air quality using pollutant concentration data")

# -------------------------------
# City Selection
# -------------------------------
city_list = ['Kolkata', 'Bengaluru', 'Chennai', 'Mumbai', 'Hyderabad', 'Delhi']
City = st.selectbox("Select City", city_list)

# -------------------------------
# Numeric Inputs
# -------------------------------
PM2 = st.number_input("PM2.5", min_value=0.0)
PM10 = st.number_input("PM10", min_value=0.0)
NO2 = st.number_input("NO2", min_value=0.0)
SO2 = st.number_input("SO2", min_value=0.0)
CO = st.number_input("CO", min_value=0.0)
O3 = st.number_input("O3", min_value=0.0)
Temperature = st.number_input("Temperature (°C)")
Humidity = st.number_input("Humidity (%)")
AQI_Score = st.number_input("AQI Score", min_value=0.0)

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("🔍 Predict Air Quality"):

    # Encode city
    city_encoded = ohe_city.transform([[City]])

    # Numeric features
    numeric_features = np.array([[PM2, PM10, NO2, SO2, CO, O3,
                                  Temperature, Humidity, AQI_Score]])

    # Combine features
    final_input = np.hstack([numeric_features, city_encoded])

    # Scale
    final_input_scaled = scale_model.transform(final_input)

    # Predict
    prediction = knn_model.predict(final_input_scaled)

    # Decode label
    result = label_enco.inverse_transform(prediction)

    # Display result
    st.success(f"✅ Predicted Air Quality: **{result[0]}**")
    
