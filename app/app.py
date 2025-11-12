# -*- coding: utf-8 -*-
"""
Created on Sat Nov  8 01:45:30 2025

@author: USER
"""
from flask import Flask, request, jsonify
import joblib
import numpy as np
import os
import sys

# Prevent Flask from autoreloading if it causes path errors
os.environ["FLASK_RUN_FROM_CLI"] = "false"

# Initialize Flask app
app = Flask(__name__)

# ---- Safe Path Handling ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../model/house_price_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "../model/scaler.pkl")

# ---- Load model and scaler ----
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    print(f"❌ Error loading model/scaler: {e}")
    sys.exit(1)

@app.route('/')
def home():
    return "🏡 House Price Prediction API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)
        scaled = scaler.transform(features)
        prediction = model.predict(scaled)[0]
        return jsonify({'Predicted_House_Price': round(float(prediction), 2)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Disable Flask auto reloader (avoids SystemExit: 1)
    app.run(debug=False)
