# -*- coding: utf-8 -*-
"""
Created on Sat Nov  8 09:29:24 2025

@author: USER
"""
import requests

url = "http://127.0.0.1:5000/predict"

# 30 values total (verify count!)
data = {
    "features": [3,2,2000,6000,1,0,8,2000,0,10,47.6,-122.3,1800,6000,
                 0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0]
}

response = requests.post(url, json=data)
print(response.json())
