import streamlit as st
import numpy as np
import joblib

model = joblib.load(
    "decision_tree_model.pkl"
)

scaler = joblib.load(
    "scaler.pkl"
)

st.title(
    "House Price Prediction"
)

income = st.number_input(
    "Median Income"
)

age = st.number_input(
    "House Age"
)

rooms = st.number_input(
    "Average Rooms"
)

bedrooms = st.number_input(
    "Average Bedrooms"
)

population = st.number_input(
    "Population"
)

occupancy = st.number_input(
    "Average Occupancy"
)

latitude = st.number_input(
    "Latitude"
)

longitude = st.number_input(
    "Longitude"
)

if st.button(
    "Predict Price"
):

    data = np.array([
        [
            income,
            age,
            rooms,
            bedrooms,
            population,
            occupancy,
            latitude,
            longitude
        ]
    ])

    data = scaler.transform(
        data
    )

    prediction = model.predict(
        data
    )

    st.success(
        f"Predicted Price: ${prediction[0]*100000:.2f}"
    )