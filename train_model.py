import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import xgboost as xgb

# Load dataset
df = pd.read_csv("dataset.csv")

# Drop datetime
df = df.drop("datetime", axis=1)

# Encode categorical
le = LabelEncoder()
df["season"] = le.fit_transform(df["season"])
df["peak_load_level"] = le.fit_transform(df["peak_load_level"])
df["load_trend"] = le.fit_transform(df["load_trend"])
df["grid_stress_level"] = le.fit_transform(df["grid_stress_level"])

# Inputs & target
X = df.drop(["future_energy_consumption"], axis=1)
y = df["future_energy_consumption"]

# Scaling
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.values.reshape(-1,1))

# Save scalers
joblib.dump(scaler_X, "scalerX.pkl")
joblib.dump(scaler_y, "scalerY.pkl")

# Create sequences
time_steps = 48
X_seq, y_seq = [], []

for i in range(len(X_scaled)-time_steps):
    X_seq.append(X_scaled[i:i+time_steps])
    y_seq.append(y_scaled[i+time_steps])

X_seq, y_seq = np.array(X_seq), np.array(y_seq)

# Split
split = int(0.8*len(X_seq))
X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

# LSTM model
model = Sequential()
model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dense(32, activation="relu"))
model.add(Dense(1))
model.compile(optimizer="adam", loss="mse")

model.fit(X_train, y_train, epochs=5, batch_size=64)

# Save LSTM
model.save("lstm_model.h5")

# LSTM prediction
pred = model.predict(X_test)
pred_rescaled = scaler_y.inverse_transform(pred)
y_test_rescaled = scaler_y.inverse_transform(y_test)

# Residuals
residuals = y_test_rescaled.flatten() - pred_rescaled.flatten()

# XGBoost
X_test_flat = X_test.reshape(X_test.shape[0], -1)

xgb_model = xgb.XGBRegressor(n_estimators=150)
xgb_model.fit(X_test_flat, residuals)

joblib.dump(xgb_model, "xgb_model.pkl")

rmse = np.sqrt(mean_squared_error(y_test_rescaled, pred_rescaled))
print("Training complete. RMSE:", rmse)
