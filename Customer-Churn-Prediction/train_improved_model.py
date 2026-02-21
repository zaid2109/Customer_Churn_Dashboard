#!/usr/bin/env python3
"""
Training Script for Improved Customer Churn Model
Addresses all key interview concerns: Class Imbalance, Threshold Optimization, 
Business Cost Analysis, Feature Importance, and Cross Validation
"""

import sys
import os
sys.path.append('src')

from improved_model import ImprovedChurnModel
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🚀 TRAINING IMPROVED CUSTOMER CHURN MODEL")
    print("=" * 60)
    
    # Initialize the improved model
    model = ImprovedChurnModel()
    
    # Load data
    print("\n📁 Loading data...")
    try:
        df = model.load_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
        print(f"✅ Data loaded: {df.shape}")
    except FileNotFoundError:
        print("❌ Data file not found. Please ensure 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv' exists.")
        return
    
    # Preprocess data
    print("\n🔧 Preprocessing data...")
    X, y = model.preprocess_data()
    print(f"✅ Features: {X.shape[1]}, Target: {y.shape}")
    
    # Show class imbalance
    print(f"\n📊 Class Distribution:")
    churn_dist = y.value_counts(normalize=True)
    print(f"   No Churn: {churn_dist[0]:.1%}")
    print(f"   Churn:    {churn_dist[1]:.1%}")
    
    if churn_dist[1] < 0.3:
        print("⚠️  DETECTED CLASS IMBALANCE - Applying fixes...")
    
    # Train model with improvements
    print("\n🎯 Training improved model with all fixes...")
    print("   🔴 Class Imbalance: SMOTE + Balanced Random Forest")
    print("   🎯 Threshold Optimization: Business cost-based")
    print("   💰 Cost Analysis: FN=$100, FP=$25")
    print("   📊 Feature Importance: SHAP explanations")
    print("   🔄 Cross Validation: 5-fold stratified")
    
    X_test, y_test = model.train_model(X, y, balance_method='smote')
    
    # Save model
    print("\n💾 Saving improved model...")
    model.save_model('models/improved_churn_model.pkl')
    
    # Test with sample data
    print("\n🧪 Testing with sample predictions...")
    sample_indices = np.random.choice(len(X_test), 3, replace=False)
    
    for i, idx in enumerate(sample_indices):
        sample_data = X_test.iloc[idx].to_dict()
        prediction = model.predict_churn_risk(sample_data)
        actual = y_test.iloc[idx]
        
        print(f"\n   Sample {i+1}:")
        print(f"   Actual: {'Churn' if actual == 1 else 'No Churn'}")
        print(f"   Predicted: {'Churn' if prediction['churn_prediction'] == 1 else 'No Churn'}")
        print(f"   Probability: {prediction['churn_probability']:.3f}")
        print(f"   Risk Level: {prediction['risk_level']}")
    
    print("\n✅ TRAINING COMPLETED SUCCESSFULLY!")
    print("\n📈 Model Improvements Summary:")
    print("   ✅ Fixed class imbalance with SMOTE")
    print("   ✅ Optimized threshold for business costs")
    print("   ✅ Added SHAP feature explanations")
    print("   ✅ Implemented 5-fold cross validation")
    print("   ✅ Business cost analysis included")
    print("   ✅ Enhanced feature engineering")
    
    print("\n📁 Generated Files:")
    print("   - models/improved_churn_model.pkl")
    print("   - threshold_optimization.png")
    print("   - confusion_matrix.png")
    print("   - roc_curve.png")
    print("   - feature_importance.png")
    print("   - shap_summary.png")
    
    print("\n🌐 To start API:")
    print("   python src/improved_api.py")
    print("   Then visit: http://localhost:5000")

if __name__ == "__main__":
    main()
