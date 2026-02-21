#!/usr/bin/env python3
"""
Simple API Server for Customer Churn Prediction
"""

import sys
import os
sys.path.append('src')

from flask import Flask, request, jsonify
import joblib
import pandas as pd
import time

app = Flask(__name__)

# Load model and preprocessor
model = joblib.load('models/churn_model.pkl')
preprocessor = joblib.load('models/preprocessor.pkl')

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'timestamp': pd.Timestamp.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint."""
    try:
        # Get data
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Preprocess
        X_processed = preprocessor.transform(df)
        
        # Predict
        prediction = model.predict(X_processed)
        probability = model.predict_proba(X_processed)
        
        result = {
            'customer_id': data.get('customerID', 'unknown'),
            'churn_prediction': int(prediction[0]),
            'churn_probability': float(probability[0][1]),
            'prediction_confidence': float(max(probability[0])),
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        return jsonify({
            'success': True,
            'data': result,
            'message': 'Prediction completed successfully'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Prediction failed'
        }), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
