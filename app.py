import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# -------------------------------------------------
# 🎨 Medieval Styling
# -------------------------------------------------
st.markdown("""
<style>
body {
    background-color: #f4e4c1;
}
.stApp {
    background-color: #f4e4c1;
    font-family: "Garamond", serif;
}
h1, h2, h3 {
    color: #5a3e1b;
    text-align: center;
}
.stButton>button {
    background-color: #7a4e24;
    color: white;
    font-size: 18px;
    border-radius: 8px;
    padding: 10px 20px;
}
.stButton>button:hover {
    background-color: #5a3e1b;
    color: gold;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# 📜 Load Dataset
# -------------------------------------------------
@st.cache_data
def load_data():
    boston = fetch_openml(name="boston", version=1, as_frame=True)
    X = boston.data.apply(pd.to_numeric)
    y = pd.to_numeric(boston.target)
    return X, y

X, y = load_data()

# -------------------------------------------------
# ⚔️ Train Model
# -------------------------------------------------
@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    return model, scaler

model, scaler = train_model(X, y)

# -------------------------------------------------
# 🏰 UI
# -------------------------------------------------
st.title("🏰 Royal Estate Valuation Chamber")
st.subheader("⚔️ Enter the details of thy noble estate")

user_input = []

for column in X.columns:
    value = st.number_input(
        f"{column}",
        value=float(X[column].mean())
    )
    user_input.append(value)

input_array = np.array(user_input).reshape(1, -1)
input_scaled = scaler.transform(input_array)

# -------------------------------------------------
# 💰 Prediction
# -------------------------------------------------
if st.button("🔮 Reveal the Estate's Worth"):
    prediction = model.predict(input_scaled)[0]

    # Convert $1000s to INR Lakhs
    price_usd = prediction * 1000
    usd_to_inr = 83
    price_inr = price_usd * usd_to_inr
    price_lakh = price_inr / 100000

    st.success(
        f"👑 The Royal Treasury Values This Estate At: ₹ {round(price_lakh, 2)} Lakhs"
    )

    st.balloons()
