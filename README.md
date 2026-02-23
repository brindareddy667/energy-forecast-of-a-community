⚡ Smart Grid Energy Forecasting (LSTM + XGBoost)
📌 Overview

This project predicts future community electricity consumption using a hybrid LSTM + XGBoost model.
It helps identify peak load hours, forecast demand, and support smart grid energy planning.

An interactive dashboard is built to visualize predictions and provide real-time insights.

🎯 Objective

Forecast future energy consumption

Detect peak demand in advance

Improve prediction accuracy using hybrid model

Support smart grid and smart city planning

🗂 Dataset

Multivariate community energy dataset with features:

Temperature

Humidity

Hour of day

Season

Past energy usage

Target:

Future energy consumption

⚙️ Methodology

Data preprocessing and scaling

Time-series sequence creation

LSTM model for base prediction

Residual error calculation

XGBoost for error correction

Final hybrid prediction

💻 Tech Stack

Python

TensorFlow / Keras

XGBoost

Scikit-learn

Streamlit

📊 Output

Dashboard shows:

Future energy forecast

Peak load warnings

Grid status

Prediction vs actual graph

Model accuracy
