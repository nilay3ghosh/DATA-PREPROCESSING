# -*- coding: utf-8 -*-
"""
Created on Sat Nov  8 01:41:01 2025
@author: USER
"""
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 8 01:41:01 2025
@author: USER
"""

# preprocess_and_train.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load dataset
df = pd.read_csv(r"D:\MACHINE_LEARNING___PYTHON\DATA PREPROCESSING\data\input_data.csv")

# Features and target
X = df.drop('Sale_Price', axis=1)
y = df['Sale_Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model training
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluation
y_pred = model.predict(X_test_scaled)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# Define save path
save_dir = r"D:\MACHINE_LEARNING___PYTHON\DATA PREPROCESSING\model"
os.makedirs(save_dir, exist_ok=True)

# Save model and scaler
joblib.dump(model, os.path.join(save_dir, "house_price_model.pkl"))
joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))

print("✅ Model and Scaler saved successfully inside 'model' folder!")
