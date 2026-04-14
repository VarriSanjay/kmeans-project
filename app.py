import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Customer Segmentation App")

income = st.number_input("Annual Income (k$)", min_value=0)
score = st.number_input("Spending Score (1-100)", min_value=0, max_value=100)

if st.button("Predict Cluster"):
    data = np.array([[income, score]])
    data_scaled = scaler.transform(data)
    cluster = model.predict(data_scaled)

    st.success(f"Customer belongs to Cluster: {cluster[0]}")