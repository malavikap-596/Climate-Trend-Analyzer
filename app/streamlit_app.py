# app/streamlit_app.py
import streamlit as st
import pandas as pd

st.title("🌍 Climate Trend Analyzer")

df = pd.read_csv("data/processed/cleaned.csv")

st.subheader("Temperature Trend")
st.line_chart(df.set_index("Date")["AverageTemperature"])

st.subheader("Anomalies")
st.write(df[df['Anomaly'] == 1])

st.subheader("Summary")
st.write(df.describe())