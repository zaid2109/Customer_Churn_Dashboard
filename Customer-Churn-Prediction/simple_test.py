#!/usr/bin/env python3
"""
Simple test to check if prediction works without validation
"""

import sys
import os
sys.path.append('src')

import joblib
import pandas as pd

# Load model and preprocessor directly
model = joblib.load('models/churn_model.pkl')
preprocessor = joblib.load('models/preprocessor.pkl')

# Test data
test_data = {
    'customerID': '12345',
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 12,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'Yes',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 79.95,
    'TotalCharges': 959.40
}

try:
    # Convert to DataFrame
    df = pd.DataFrame([test_data])
    print("✅ DataFrame created successfully")
    
    # Preprocess
    X_processed = preprocessor.transform(df)
    print("✅ Data preprocessed successfully")
    
    # Predict
    prediction = model.predict(X_processed)
    probability = model.predict_proba(X_processed)
    
    print(f"✅ Prediction: {prediction[0]}")
    print(f"✅ Churn Probability: {probability[0][1]:.4f}")
    print(f"✅ No Churn Probability: {probability[0][0]:.4f}")
    
    result = {
        'customer_id': test_data['customerID'],
        'churn_prediction': int(prediction[0]),
        'churn_probability': float(probability[0][1]),
        'prediction_confidence': float(max(probability[0]))
    }
    
    print("✅ SUCCESS! Prediction completed:")
    print(f"   Customer ID: {result['customer_id']}")
    print(f"   Churn Prediction: {result['churn_prediction']}")
    print(f"   Churn Probability: {result['churn_probability']:.4f}")
    print(f"   Confidence: {result['prediction_confidence']:.4f}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
