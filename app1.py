import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("🍦 Ice Cream Sales Predictor")
st.write("Predict Ice Cream Sales based on Temperature 🌡")

# ---------------------------------------------------
# LOAD DATASET (YOUR FILE)
# ---------------------------------------------------

df = pd.read_csv("temperature_icecream_sales_550.csv")
st.header("🧹 Missing Values")

missing_values = df.isnull().sum()

st.dataframe(missing_values)

st.write("Total Missing Values:", missing_values.sum())

df = df.dropna()

# ---------------------------------------------------
# INPUT & OUTPUT
# ---------------------------------------------------

X = df.iloc[:,0].values.reshape(-1,1)   # Temperature
y = df.iloc[:,1].values                 # Sales

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

model = LinearRegression()
model.fit(X, y)

# ---------------------------------------------------
# USER INPUT
# ---------------------------------------------------

st.header("🌡 Enter Temperature")

temp = st.number_input("Temperature (°C)", value=25.0)

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if st.button("Predict Sales 🍦"):

    prediction = model.predict([[temp]])

    st.success(f"🍨 Predicted Ice Cream Sales: {int(prediction[0])}")