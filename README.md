# 🏡 CODTECH Data Science Internship — Task 3  
### End-to-End Data Science Project: **House Price Prediction System**

---

## 📘 Overview
This project was developed as part of **CODTECH Data Science Internship Task-3**.  
The objective is to design a **complete data science pipeline** — from **data preprocessing and model training** to **deployment using Flask API** — that predicts **house prices** based on multiple property features.

---

## 🎯 Objective
> Develop a full data science project — from data collection and preprocessing to model deployment using Flask or FastAPI.

**Deliverable:** A deployed API or web app showcasing the model's functionality.

---

## 📂 Project Structure

DATA_PREPROCESSING/
│
├── data/
│ └── input_data.csv
│
├── model/
│ ├── house_price_model.pkl
│ └── scaler.pkl
│
├── app/
│ ├── app.py
│ ├── test_request.py
│ └── requirements.txt
│
├── preprocess_and_train.py
└── README.md


---

## 🧠 Technologies Used

| Category | Tools / Libraries |
|-----------|-------------------|
| Programming Language | Python 3.10 |
| Data Processing | `pandas`, `numpy` |
| Machine Learning | `scikit-learn`, `RandomForestRegressor` |
| Model Serialization | `joblib` |
| API Framework | `Flask` |
| HTTP Client | `requests` |

---

## 📊 Dataset Description

**Dataset:** `input_data.csv`  
**Target Variable:** `Sale_Price` (continuous — house price)

**Number of Features:** 30 (all numeric or binary)

| Feature | Description |
|----------|-------------|
| No of Bedrooms | Number of bedrooms in the house |
| No of Bathrooms | Number of bathrooms |
| Flat Area (in Sqft) | Total flat area |
| Lot Area (in Sqft) | Lot area |
| No of Floors | Number of floors |
| No of Times Visited | How many times property was visited |
| Overall Grade | Overall rating of house |
| Area of the House from Basement (in Sqft) | House area excluding basement |
| Basement Area (in Sqft) | Basement area |
| Age of House (in Years) | House age |
| Latitude / Longitude | Geolocation features |
| Living Area after Renovation (in Sqft) | Updated living area |
| Lot Area after Renovation (in Sqft) | Updated lot area |
| Years Since Renovation | Time since last renovation |
| Condition_of_the_House_* | One-hot encoded house condition |
| Ever_Renovated_Yes | 1 if renovated, 0 otherwise |
| Waterfront_View_Yes | 1 if house has waterfront view |
| Zipcode_Group_* | One-hot encoded ZIP region |

---

## 🧩 Step-by-Step Implementation

### 1️⃣ Data Preprocessing
- Loaded dataset using **pandas**
- Checked missing values and duplicates  
- Scaled numerical data using **StandardScaler**
- Split data: 80% training, 20% testing

### 2️⃣ Model Training
- Used **RandomForestRegressor** for regression task
- Evaluated with metrics:
  - MAE (Mean Absolute Error)
  - MSE (Mean Squared Error)
  - R² Score

```python
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

3️⃣ Model Saving
import joblib
joblib.dump(model, "model/house_price_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

4️⃣ API Development (Flask)

Created a Flask API to serve model predictions.

File: app/app.py

from flask import Flask, request, jsonify
import joblib, numpy as np, os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "../model/house_price_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "../model/scaler.pkl"))

@app.route('/')
def home():
    return "🏡 House Price Prediction API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)
        scaled = scaler.transform(features)
        pred = model.predict(scaled)[0]
        return jsonify({'Predicted_House_Price': round(float(pred), 2)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=False)

5️⃣ Testing API (Local)

File: app/test_request.py

import requests

url = "http://127.0.0.1:5000/predict"
data = {
    "features": [3,2,2000,6000,1,0,8,2000,0,10,47.6,-122.3,1800,6000,
                 0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0]
}

response = requests.post(url, json=data)
print(response.json())


Output:

{"Predicted_House_Price": 609269.9}

🧪 Model Evaluation
Metric	Result
MAE	45682.27
MSE	8203643291.44
R² Score	0.92

(Values may slightly differ on retraining.)

⚙️ requirements.txt
flask
numpy
pandas
scikit-learn
joblib
requests


Install dependencies:

pip install -r requirements.txt

🚀 Running the Project
Step 1 — Train Model
python preprocess_and_train.py

Step 2 — Run Flask API
python app/app.py


Server will start at:

http://127.0.0.1:5000

Step 3 — Send Prediction Request
python app/test_request.py

🌐 Example API Usage

POST → /predict

Body:

{
  "features": [3,2,2000,6000,1,0,8,2000,0,10,47.6,-122.3,1800,6000,
               0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0]
}


Response:

{"Predicted_House_Price": 609269.9}

✅ Task Completion Summary
Task Requirement	Status
Data Preprocessing	✅ Completed
Model Training	✅ Completed
Model Evaluation	✅ Completed
Model Deployment (Flask)	✅ Completed
Testing with Requests	✅ Completed
Full Workflow Automation	✅ Completed
🏁 Conclusion

This project successfully implements a complete machine learning pipeline for house price prediction — from data preparation and training to real-time deployment with Flask API.
It demonstrates strong data engineering, model building, and deployment skills aligned with Task 3 of CODTECH Data Science Internship.

👤 Author

Name: Nilay Ghosh
Program: B.Tech CSE, 6th Semester — MAKAUT
Internship: CODTECH — Data Science Internship
Task: 3 — End-to-End Data Science Project (Flask Deployment)

📧 Contact

For any queries or collaboration:

📩 Email: nilayghosh.cse@gmail.com

🔗 GitHub: github.com/NilayGhoshAI