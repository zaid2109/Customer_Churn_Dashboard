#!/usr/bin/env python3
"""
Test script to debug prediction issues
"""

import os
import sys
import joblib
import pandas as pd

# Set environment variables
os.environ['MODEL_PATH'] = '../models/churn_model.pkl'
os.environ['PREPROCESSOR_PATH'] = '../models/preprocessor.pkl'

def test_model_loading():
    """Test if model and preprocessor can be loaded"""
    try:
        model = joblib.load('models/churn_model.pkl')
        preprocessor = joblib.load('models/preprocessor.pkl')
        print("✅ Model and preprocessor loaded successfully")
        return model, preprocessor
    except Exception as e:
        print(f"❌ Error loading model/preprocessor: {e}")
        return None, None

def test_prediction():
    """Test prediction with sample data"""
    model, preprocessor = test_model_loading()
    if model is None or preprocessor is None:
        return
    
    # Sample data matching the training format
    sample_data = {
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
        df = pd.DataFrame([sample_data])
        print(f"✅ DataFrame created: {df.shape}")
        
        # Preprocess
        X_processed = preprocessor.transform(df)
        print(f"✅ Data preprocessed: {X_processed.shape}")
        
        # Predict
        prediction = model.predict(X_processed)
        probability = model.predict_proba(X_processed)
        
        print(f"✅ Prediction successful: {prediction[0]}")
        print(f"✅ Probability: {probability[0]}")
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_prediction()
