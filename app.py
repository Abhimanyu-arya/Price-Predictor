import streamlit as st
import pickle
import numpy as np
import pandas as pd

with open("models/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

with open("models/best_rf_model.pkl", "rb") as f:
    model = pickle.load(f)

train_df = pd.read_csv("Dataset/train.csv")

city_locations = {
    city: sorted(train_df[train_df["city"] == city]["location"].unique().tolist())
    for city in sorted(train_df["city"].unique())
}

st.set_page_config(page_title="UrbanNest Rent Predictor", page_icon="🏠")
st.title("UrbanNest Rent Predictor")
st.markdown("Estimate monthly rent for properties across Mumbai, Pune, Delhi, and Hisar.")

col1, col2 = st.columns(2)

with col1:
    city = st.selectbox("City", sorted(train_df["city"].unique()))
    location = st.selectbox("Location", city_locations[city])
    property_type = st.selectbox("Property Type", sorted(train_df["property_type"].unique()))
    status = st.selectbox("Furnishing Status", ["Unfurnished", "Semi-Furnished", "Furnished"])
    bhk = st.selectbox("Property Category", [1, 0], format_func=lambda x: "BHK" if x == 1 else "RK")

with col2:
    size = st.number_input("Size (sq ft)", min_value=150, max_value=15000, value=800, step=50)
    rooms = st.number_input("Number of Rooms", min_value=1, max_value=12, value=2)
    bathrooms = st.number_input("Bathrooms", min_value=0, max_value=10, value=2)
    balconies = st.number_input("Balconies", min_value=0, max_value=8, value=1)
    security_deposit = st.number_input("Security Deposit (₹)", min_value=0, max_value=1500000, value=50000, step=5000)

col3, col4 = st.columns(2)
with col3:
    is_negotiable = st.selectbox("Price Negotiable?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
with col4:
    verification_days = st.number_input("Days Since Listed", min_value=0, max_value=1825, value=30)

lat_avg = train_df[train_df["location"] == location]["latitude"].mean()
lon_avg = train_df[train_df["location"] == location]["longitude"].mean()

if st.button("Predict Rent"):
    city_enc = encoders["city"].transform([city])[0]
    location_enc = encoders["location"].transform([location])[0]
    status_enc = encoders["Status"].transform([status])[0]
    prop_enc = encoders["property_type"].transform([property_type])[0]

    features = np.array([[
        location_enc, city_enc, lat_avg, lon_avg,
        bathrooms, balconies, is_negotiable, security_deposit,
        status_enc, size, bhk, rooms, prop_enc, verification_days
    ]])

    prediction = model.predict(features)[0]
    st.success(f"Estimated Monthly Rent: ₹{prediction:,.0f}")
    st.caption(f"Location coordinates used: ({lat_avg:.4f}, {lon_avg:.4f})")
