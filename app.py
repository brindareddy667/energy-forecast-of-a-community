import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Smart Grid AI", layout="wide")

st.title("⚡ AI Smart Grid Energy Forecasting Dashboard")
st.write("Hybrid LSTM + XGBoost based Community Energy Prediction System")

# LOAD DATA
pred = joblib.load("future_predictions.pkl")
actual = joblib.load("actual_values.pkl")

pred = np.array(pred).flatten()
actual = np.array(actual).flatten()

# MODEL ACCURACY
mape = np.mean(np.abs((actual - pred)/actual))*100
accuracy = 100-mape

# SIDEBAR
st.sidebar.header("⚙️ Dashboard Controls")

hours = st.sidebar.slider("Select future hours to forecast",1,48,24)

st.sidebar.subheader("Model Accuracy")
st.sidebar.success(f"{accuracy:.2f}% accurate")

st.sidebar.write("Model: Hybrid LSTM + XGBoost")
st.sidebar.write("Dataset: Community Energy Data")

# =============================
# FUTURE FORECAST GRAPH
# =============================
st.subheader("🔮 Future Community Energy Forecast")

fig, ax = plt.subplots(figsize=(12,5))
ax.plot(pred[:hours], marker='o', label="Predicted Energy")
ax.set_xlabel("Future Hours")
ax.set_ylabel("Energy Consumption")
ax.legend()
st.pyplot(fig)

# =============================
# PEAK ALERT SYSTEM
# =============================
st.subheader("🚨 Peak Load Alerts")

for i,val in enumerate(pred[:hours]):
    if val>850:
        st.error(f"Hour {i+1}: Critical Peak Expected")
    elif val>650:
        st.warning(f"Hour {i+1}: High Demand Expected")
    else:
        st.success(f"Hour {i+1}: Normal")

# =============================
# SMART GRID STATUS
# =============================
st.subheader("🏭 Smart Grid Status")

avg = np.mean(pred[:hours])

if avg>850:
    st.error("Grid under heavy stress")
elif avg>650:
    st.warning("Moderate grid load")
else:
    st.success("Grid stable and safe")

# =============================
# LIVE USER PREDICTION
# =============================
st.subheader("🔎 Live Community Demand Prediction")

temp = st.slider("Temperature (°C)",15,45,30)
hour = st.slider("Current Hour",0,23,18)
humidity = st.slider("Humidity %",20,90,50)

if st.button("Predict Current Demand"):
    base = float(np.mean(pred[:24]))
    variation = (temp*0.7 + hour*1.5 + humidity*0.3)
    live_pred = base + variation

    st.write("### Predicted Current Energy:", round(live_pred,2))

    if live_pred>850:
        st.error("🚨 Critical Peak Load Right Now")
    elif live_pred>650:
        st.warning("⚠️ High Demand Currently")
    else:
        st.success("Normal Demand")

# =============================
# SCENARIO SIMULATION
# =============================
st.subheader("🌍 Scenario Simulation")

scenario = st.selectbox(
"Choose scenario",
["Normal Day","Summer Heatwave","Festival Evening"]
)

if scenario=="Summer Heatwave":
    st.warning("High AC usage → demand spike expected")
    st.write("Predicted demand increase: +20%")

elif scenario=="Festival Evening":
    st.warning("Lights & celebrations → peak load expected")
    st.write("Predicted demand increase: +30%")

else:
    st.success("Normal consumption expected")

# =============================
# ACTUAL VS PRED GRAPH
# =============================
st.subheader("📊 Prediction vs Actual Comparison")

fig2, ax2 = plt.subplots(figsize=(12,5))
ax2.plot(actual[:hours], label="Actual")
ax2.plot(pred[:hours], label="Predicted")
ax2.legend()
st.pyplot(fig2)

# =============================
# MODEL INFO
# =============================
st.subheader("📈 Model Information")

st.write(f"Overall Model Accuracy: {accuracy:.2f}%")
st.write("Algorithm Used: Hybrid LSTM + XGBoost")
st.write("Application: Smart grid planning & peak load prediction")
