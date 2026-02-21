"""
Prediction Script for Customer Churn Prediction

This script provides functionality to make predictions on new data using
the trained churn prediction model.

Author: Customer Churn Prediction Project
Date: 2026
"""

import pandas as pd
import numpy as np
import joblib
import argparse
import json
import os
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class ChurnPredictor:
    """
    A class for making customer churn predictions using trained models.
    """
    
    def __init__(self, model_path="../models/churn_model.pkl", 
                 preprocessor_path="../models/preprocessor.pkl",
                 threshold=0.5):
        """
        Initialize the predictor with trained model and preprocessor.
        
        Args:
            model_path (str): Path to the trained model file
            preprocessor_path (str): Path to the preprocessor file
            threshold (float): Classification threshold for churn prediction
        """
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.threshold = threshold
        self.model = None
        self.preprocessor = None
        self.is_loaded = False
        
        # Load model and preprocessor
        self.load_model()
    
    def load_model(self):
        """Load the trained model and preprocessor."""
        try:
            print(f"Loading model from {self.model_path}...")
            self.model = joblib.load(self.model_path)
            
            print(f"Loading preprocessor from {self.preprocessor_path}...")
            self.preprocessor = joblib.load(self.preprocessor_path)
            
            self.is_loaded = True
            print("Model and preprocessor loaded successfully!")
            
        except FileNotFoundError as e:
            print(f"Error loading model: {e}")
            print("Please ensure the model files exist in the specified paths.")
            self.is_loaded = False
    
    def predict_single(self, customer_data):
        """
        Make prediction for a single customer.
        
        Args:
            customer_data (dict): Dictionary containing customer features
            
        Returns:
            dict: Prediction results with probability and classification
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded. Please check model files.")
        
        # Convert dictionary to DataFrame
        df = pd.DataFrame([customer_data])
        
        # Preprocess the data
        X_processed = self.preprocessor.transform(df)
        
        # Make prediction
        churn_probability = self.model.predict_proba(X_processed)[0, 1]
        churn_prediction = int(churn_probability >= self.threshold)
        
        # Create result dictionary
        result = {
            'customer_id': customer_data.get('customerID', 'Unknown'),
            'churn_probability': float(churn_probability),
            'churn_prediction': churn_prediction,
            'risk_level': self._get_risk_level(churn_probability),
            'prediction_timestamp': datetime.now().isoformat(),
            'threshold_used': self.threshold
        }
        
        return result
    
    def predict_batch(self, customer_data_list):
        """
        Make predictions for multiple customers.
        
        Args:
            customer_data_list (list): List of dictionaries containing customer features
            
        Returns:
            list: List of prediction results
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded. Please check model files.")
        
        # Convert list of dictionaries to DataFrame
        df = pd.DataFrame(customer_data_list)
        
        # Preprocess the data
        X_processed = self.preprocessor.transform(df)
        
        # Make predictions
        churn_probabilities = self.model.predict_proba(X_processed)[:, 1]
        churn_predictions = (churn_probabilities >= self.threshold).astype(int)
        
        # Create results list
        results = []
        for i, customer_data in enumerate(customer_data_list):
            result = {
                'customer_id': customer_data.get('customerID', f'Customer_{i+1}'),
                'churn_probability': float(churn_probabilities[i]),
                'churn_prediction': int(churn_predictions[i]),
                'risk_level': self._get_risk_level(churn_probabilities[i]),
                'prediction_timestamp': datetime.now().isoformat(),
                'threshold_used': self.threshold
            }
            results.append(result)
        
        return results
    
    def predict_from_file(self, input_file, output_file=None):
        """
        Make predictions from a CSV file.
        
        Args:
            input_file (str): Path to input CSV file
            output_file (str): Path to save results (optional)
            
        Returns:
            pd.DataFrame: Prediction results
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded. Please check model files.")
        
        print(f"Loading data from {input_file}...")
        df = pd.read_csv(input_file)
        print(f"Data loaded: {len(df)} customers")
        
        # Convert DataFrame to list of dictionaries
        customer_data_list = df.to_dict('records')
        
        # Make predictions
        results = self.predict_batch(customer_data_list)
        
        # Convert results to DataFrame
        results_df = pd.DataFrame(results)
        
        # Save results if output file specified
        if output_file:
            results_df.to_csv(output_file, index=False)
            print(f"Results saved to {output_file}")
        
        return results_df
    
    def _get_risk_level(self, probability):
        """
        Categorize risk level based on churn probability.
        
        Args:
            probability (float): Churn probability
            
        Returns:
            str: Risk level category
        """
        if probability >= 0.8:
            return "Very High"
        elif probability >= 0.6:
            return "High"
        elif probability >= 0.4:
            return "Medium"
        elif probability >= 0.2:
            return "Low"
        else:
            return "Very Low"
    
    def get_feature_importance(self):
        """
        Get feature importance from the trained model.
        
        Returns:
            pd.DataFrame: Feature importance scores
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded. Please check model files.")
        
        if hasattr(self.model, 'feature_importances_'):
            feature_names = self.preprocessor.feature_columns
            importance_scores = self.model.feature_importances_
            
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance_scores
            }).sort_values('importance', ascending=False)
            
            return importance_df
        else:
            print("Model does not support feature importance")
            return None
    
    def explain_prediction(self, customer_data):
        """
        Provide explanation for a single prediction (if supported).
        
        Args:
            customer_data (dict): Customer data
            
        Returns:
            dict: Explanation with key contributing factors
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded. Please check model files.")
        
        # Get prediction
        prediction = self.predict_single(customer_data)
        
        # Get feature importance
        importance_df = self.get_feature_importance()
        
        if importance_df is not None:
            # Get top contributing features
            top_features = importance_df.head(10).to_dict('records')
            
            explanation = {
                'prediction': prediction,
                'top_factors': top_features,
                'explanation_text': self._generate_explanation_text(prediction, top_features)
            }
        else:
            explanation = {
                'prediction': prediction,
                'top_factors': [],
                'explanation_text': "Feature-level explanation not available for this model type."
            }
        
        return explanation
    
    def _generate_explanation_text(self, prediction, top_features):
        """Generate human-readable explanation text."""
        prob = prediction['churn_probability']
        risk_level = prediction['risk_level']
        
        explanation = f"Customer has a {risk_level.lower()} risk of churn ({prob:.1%} probability)."
        
        if top_features:
            explanation += " Key factors contributing to this prediction include:\n"
            for i, feature in enumerate(top_features[:5], 1):
                explanation += f"  {i}. {feature['feature']} (importance: {feature['importance']:.3f})\n"
        
        return explanation
    
    def set_threshold(self, new_threshold):
        """
        Update the classification threshold.
        
        Args:
            new_threshold (float): New threshold value (0-1)
        """
        if not 0 <= new_threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        
        self.threshold = new_threshold
        print(f"Classification threshold updated to {new_threshold}")
    
    def get_model_info(self):
        """
        Get information about the loaded model.
        
        Returns:
            dict: Model information
        """
        if not self.is_loaded:
            return {"error": "Model not loaded"}
        
        info = {
            'model_type': type(self.model).__name__,
            'threshold': self.threshold,
            'feature_count': len(self.preprocessor.feature_columns) if hasattr(self.preprocessor, 'feature_columns') else 'Unknown',
            'model_path': self.model_path,
            'preprocessor_path': self.preprocessor_path
        }
        
        return info


def create_sample_customer():
    """Create a sample customer dictionary for testing."""
    return {
        'customerID': 'TEST001',
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 2,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 75.5,
        'TotalCharges': 151.0
    }


def interactive_prediction():
    """Interactive prediction mode for user input."""
    print("\n🔮 INTERACTIVE CHURN PREDICTION")
    print("=" * 50)
    
    # Initialize predictor
    predictor = ChurnPredictor()
    
    if not predictor.is_loaded:
        print("Cannot proceed without loaded model.")
        return
    
    while True:
        print("\nChoose an option:")
        print("1. Predict single customer")
        print("2. Predict from CSV file")
        print("3. View model information")
        print("4. Change prediction threshold")
        print("5. Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            print("\nSingle Customer Prediction")
            print("-" * 30)
            
            # Use sample customer for demo
            customer = create_sample_customer()
            print("Using sample customer data...")
            
            result = predictor.predict_single(customer)
            print(f"\nPrediction Results:")
            print(f"Customer ID: {result['customer_id']}")
            print(f"Churn Probability: {result['churn_probability']:.1%}")
            print(f"Churn Prediction: {'Yes' if result['churn_prediction'] == 1 else 'No'}")
            print(f"Risk Level: {result['risk_level']}")
            
            # Get explanation
            explanation = predictor.explain_prediction(customer)
            print(f"\nExplanation:")
            print(explanation['explanation_text'])
            
        elif choice == '2':
            print("\nBatch Prediction from File")
            print("-" * 30)
            
            input_file = input("Enter input CSV file path: ").strip()
            if os.path.exists(input_file):
                output_file = input("Enter output file path (press Enter for console output): ").strip()
                output_file = output_file if output_file else None
                
                results = predictor.predict_from_file(input_file, output_file)
                
                print(f"\nBatch Prediction Results:")
                print(f"Total customers: {len(results)}")
                print(f"Predicted churners: {results['churn_prediction'].sum()}")
                print(f"Average churn probability: {results['churn_probability'].mean():.1%}")
                
                if output_file is None:
                    print("\nFirst 5 predictions:")
                    print(results.head())
            else:
                print("File not found!")
                
        elif choice == '3':
            print("\nModel Information")
            print("-" * 30)
            
            info = predictor.get_model_info()
            for key, value in info.items():
                print(f"{key}: {value}")
                
        elif choice == '4':
            print("\nChange Prediction Threshold")
            print("-" * 30)
            
            try:
                new_threshold = float(input(f"Enter new threshold (current: {predictor.threshold}): "))
                predictor.set_threshold(new_threshold)
            except ValueError:
                print("Invalid threshold value!")
                
        elif choice == '5':
            print("Exiting...")
            break
            
        else:
            print("Invalid choice!")


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(description='Customer Churn Prediction')
    parser.add_argument('--mode', type=str, choices=['single', 'batch', 'interactive', 'info'],
                       default='interactive', help='Prediction mode')
    parser.add_argument('--input', type=str, help='Input file for batch prediction')
    parser.add_argument('--output', type=str, help='Output file for batch prediction')
    parser.add_argument('--model', type=str, default='../models/churn_model.pkl',
                       help='Path to trained model')
    parser.add_argument('--preprocessor', type=str, default='../models/preprocessor.pkl',
                       help='Path to preprocessor')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold')
    
    args = parser.parse_args()
    
    print("🔮 CUSTOMER CHURN PREDICTION")
    print("=" * 50)
    
    # Initialize predictor
    predictor = ChurnPredictor(
        model_path=args.model,
        preprocessor_path=args.preprocessor,
        threshold=args.threshold
    )
    
    if not predictor.is_loaded:
        print("Cannot proceed without loaded model.")
        return
    
    if args.mode == 'interactive':
        interactive_prediction()
        
    elif args.mode == 'single':
        # Single customer prediction
        customer = create_sample_customer()
        result = predictor.predict_single(customer)
        print(json.dumps(result, indent=2))
        
    elif args.mode == 'batch':
        # Batch prediction
        if not args.input:
            print("Input file required for batch prediction")
            return
        
        results = predictor.predict_from_file(args.input, args.output)
        print(f"Processed {len(results)} customers")
        print(f"Predicted churners: {results['churn_prediction'].sum()}")
        
    elif args.mode == 'info':
        # Model information
        info = predictor.get_model_info()
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
