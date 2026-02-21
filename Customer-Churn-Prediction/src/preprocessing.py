"""
Data Preprocessing Module for Customer Churn Prediction

This module contains functions for cleaning, transforming, and preparing
the Telco Customer Churn dataset for modeling.

Author: Customer Churn Prediction Project
Date: 2026
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class ChurnDataPreprocessor:
    """
    A comprehensive data preprocessing pipeline for customer churn prediction.
    """
    
    def __init__(self):
        """Initialize the preprocessor."""
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.numeric_features = None
        self.is_fitted = False
    
    def clean_data(self, df):
        """
        Clean the raw dataset by handling missing values and data types.
        
        Args:
            df (pd.DataFrame): Raw dataset
            
        Returns:
            pd.DataFrame: Cleaned dataset
        """
        print("Starting data cleaning...")
        
        # Make a copy to avoid modifying original data
        df_clean = df.copy()
        
        # Convert TotalCharges to numeric
        df_clean['TotalCharges'] = df_clean['TotalCharges'].replace(' ', np.nan)
        df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
        
        # Handle missing TotalCharges (new customers with tenure 0)
        df_clean['TotalCharges'].fillna(0, inplace=True)
        
        # Remove customerID as it's not useful for modeling
        if 'customerID' in df_clean.columns:
            df_clean = df_clean.drop('customerID', axis=1)
        
        # Encode binary variables
        df_clean = self._encode_binary_variables(df_clean)
        
        # One-hot encode categorical variables
        df_clean = self._one_hot_encode_categorical(df_clean)
        
        # Check for duplicates
        duplicates = df_clean.duplicated().sum()
        if duplicates > 0:
            print(f"Removing {duplicates} duplicate rows...")
            df_clean = df_clean.drop_duplicates()
        
        print(f"Data cleaning completed. Shape: {df_clean.shape}")
        return df_clean
    
    def _encode_binary_variables(self, df):
        """Encode binary categorical variables."""
        # Encode gender (Male=1, Female=0)
        df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
        
        # Encode other binary variables (Yes=1, No=0)
        binary_vars = ['Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                      'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
                      'StreamingTV', 'StreamingMovies', 'PaperlessBilling', 'Churn']
        
        for var in binary_vars:
            if var in df.columns:
                # Handle 'No phone service' and 'No internet service' values
                if var in ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                          'TechSupport', 'StreamingTV', 'StreamingMovies']:
                    df[var] = df[var].map({'Yes': 1, 'No': 0, 'No phone service': 0, 'No internet service': 0})
                else:
                    df[var] = df[var].map({'Yes': 1, 'No': 0})
        
        return df
    
    def _one_hot_encode_categorical(self, df):
        """One-hot encode multi-category variables."""
        categorical_vars = ['Contract', 'PaymentMethod', 'InternetService']
        
        # Only encode variables that exist in the dataframe
        existing_categorical = [var for var in categorical_vars if var in df.columns]
        
        if existing_categorical:
            df = pd.get_dummies(df, columns=existing_categorical, drop_first=True)
        
        return df
    
    def create_features(self, df):
        """
        Create engineered features based on EDA insights.
        
        Args:
            df (pd.DataFrame): Cleaned dataset
            
        Returns:
            pd.DataFrame: Dataset with engineered features
        """
        print("Creating engineered features...")
        
        df_featured = df.copy()
        
        # 1. Tenure groups
        df_featured['tenure_group'] = pd.cut(df_featured['tenure'], 
                                           bins=[0, 12, 24, 48, 60, 72],
                                           labels=['0-12', '13-24', '25-48', '49-60', '61-72'],
                                           include_lowest=True)
        
        # 2. Monthly charge groups
        df_featured['monthly_charge_group'] = pd.cut(df_featured['MonthlyCharges'], 
                                                  bins=[0, 30, 50, 70, 90, 120],
                                                  labels=['Low', 'Medium-Low', 'Medium', 'Medium-High', 'High'],
                                                  include_lowest=True)
        
        # 3. Average monthly spend
        df_featured['avg_monthly_spend'] = np.where(
            df_featured['tenure'] > 0,
            df_featured['TotalCharges'] / df_featured['tenure'],
            df_featured['MonthlyCharges']
        )
        
        # 4. Customer lifetime value estimate
        df_featured['clv_estimate'] = df_featured['TotalCharges'] + (df_featured['MonthlyCharges'] * 12)
        
        # 5. Total services count
        service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
                       'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
        existing_service_cols = [col for col in service_cols if col in df_featured.columns]
        if existing_service_cols:
            df_featured['total_services'] = df_featured[existing_service_cols].sum(axis=1)
        else:
            df_featured['total_services'] = 0
        
        # 6. Has internet service
        if 'InternetService_Fiber optic' in df_featured.columns and 'InternetService_No' in df_featured.columns:
            df_featured['has_internet'] = ((df_featured['InternetService_Fiber optic'] == 0) & 
                                          (df_featured['InternetService_No'] == 0)).astype(int)
        else:
            df_featured['has_internet'] = 1  # Assume they have internet if columns don't exist
        
        # 7. Is new customer
        df_featured['is_new_customer'] = (df_featured['tenure'] <= 12).astype(int)
        
        # 8. High value customer
        median_monthly = df_featured['MonthlyCharges'].median()
        df_featured['is_high_value'] = (df_featured['MonthlyCharges'] > median_monthly).astype(int)
        
        # 9. Contract risk score
        if 'Contract_One year' in df_featured.columns and 'Contract_Two year' in df_featured.columns:
            df_featured['contract_risk_score'] = np.where(
                (df_featured['Contract_One year'] == 0) & (df_featured['Contract_Two year'] == 0),
                3,  # Month-to-month
                np.where(df_featured['Contract_Two year'] == 1, 1, 2)  # Two year vs One year
            )
        else:
            df_featured['contract_risk_score'] = 2  # Assume medium risk
        
        # 10. Payment risk score
        if 'PaymentMethod_Electronic check' in df_featured.columns and 'PaymentMethod_Mailed check' in df_featured.columns:
            df_featured['payment_risk_score'] = np.where(
                df_featured['PaymentMethod_Electronic check'] == 1,
                3,
                np.where(df_featured['PaymentMethod_Mailed check'] == 1, 2, 1)
            )
        else:
            df_featured['payment_risk_score'] = 2  # Assume medium risk
        
        # One-hot encode the new categorical features
        df_featured = pd.get_dummies(df_featured, columns=['tenure_group', 'monthly_charge_group'], drop_first=True)
        
        print(f"Feature engineering completed. Shape: {df_featured.shape}")
        return df_featured
    
    def prepare_features(self, df, target_column='Churn'):
        """
        Prepare features for modeling by separating features and target.
        
        Args:
            df (pd.DataFrame): Dataset with engineered features
            target_column (str): Name of the target column
            
        Returns:
            tuple: (X, y) features and target
        """
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        X = df.drop(target_column, axis=1)
        y = df[target_column]
        
        print(f"Features prepared: {X.shape[1]} features, {len(y)} samples")
        return X, y
    
    def scale_features(self, X_train, X_test=None):
        """
        Scale numeric features using StandardScaler.
        
        Args:
            X_train (pd.DataFrame): Training features
            X_test (pd.DataFrame, optional): Test features
            
        Returns:
            tuple: Scaled training and test features
        """
        # Identify numeric features
        self.numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # Fit scaler on training data
        X_train_scaled = X_train.copy()
        X_train_scaled[self.numeric_features] = self.scaler.fit_transform(X_train[self.numeric_features])
        
        # Transform test data if provided
        if X_test is not None:
            X_test_scaled = X_test.copy()
            X_test_scaled[self.numeric_features] = self.scaler.transform(X_test[self.numeric_features])
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def fit(self, df, target_column='Churn'):
        """
        Fit the preprocessor on the training data.
        
        Args:
            df (pd.DataFrame): Training dataset
            target_column (str): Name of the target column
            
        Returns:
            tuple: (X_train_scaled, y_train)
        """
        print("Fitting preprocessor on training data...")
        
        # Clean data
        df_clean = self.clean_data(df)
        
        # Create features
        df_featured = self.create_features(df_clean)
        
        # Prepare features
        X, y = self.prepare_features(df_featured, target_column)
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scale_features(X)
        
        self.is_fitted = True
        print("Preprocessor fitted successfully!")
        
        return X_scaled, y
    
    def transform(self, df, target_column='Churn'):
        """
        Transform new data using the fitted preprocessor.
        
        Args:
            df (pd.DataFrame): New dataset to transform
            target_column (str): Name of the target column (optional)
            
        Returns:
            tuple: (X_scaled, y) if target_column provided, else X_scaled
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming data")
        
        print("Transforming data...")
        
        # Clean data
        df_clean = self.clean_data(df)
        
        # Create features
        df_featured = self.create_features(df_clean)
        
        # Prepare features
        if target_column in df_featured.columns:
            X, y = self.prepare_features(df_featured, target_column)
        else:
            X = df_featured
            y = None
        
        # Ensure all expected columns are present
        missing_cols = set(self.feature_columns) - set(X.columns)
        for col in missing_cols:
            X[col] = 0  # Add missing columns with zeros
        
        # Ensure columns are in the same order as training
        X = X[self.feature_columns]
        
        # Scale features
        X_scaled = self.scale_features(X)
        
        print("Data transformation completed!")
        
        if y is not None:
            return X_scaled, y
        return X_scaled
    
    def get_feature_info(self):
        """
        Get information about the features used in the model.
        
        Returns:
            dict: Feature information
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted first")
        
        return {
            'feature_columns': self.feature_columns,
            'numeric_features': self.numeric_features,
            'total_features': len(self.feature_columns),
            'numeric_features_count': len(self.numeric_features),
            'categorical_features_count': len(self.feature_columns) - len(self.numeric_features)
        }


def load_and_preprocess_data(file_path, target_column='Churn', test_size=0.2, random_state=42):
    """
    Convenience function to load and preprocess data from file.
    
    Args:
        file_path (str): Path to the CSV file
        target_column (str): Name of the target column
        test_size (float): Proportion of data for testing
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, preprocessor)
    """
    from sklearn.model_selection import train_test_split
    
    print(f"Loading data from {file_path}...")
    
    # Load data
    df = pd.read_csv(file_path)
    print(f"Data loaded. Shape: {df.shape}")
    
    # Initialize preprocessor
    preprocessor = ChurnDataPreprocessor()
    
    # Split data before preprocessing to avoid data leakage
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df[target_column])
    
    # Fit preprocessor on training data
    X_train, y_train = preprocessor.fit(train_df, target_column)
    
    # Transform test data
    X_test, y_test = preprocessor.transform(test_df, target_column)
    
    print("Data preprocessing completed!")
    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    # Example usage
    print("Churn Data Preprocessor")
    print("=" * 50)
    
    # Example with sample data path
    sample_path = "../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    
    try:
        X_train, X_test, y_train, y_test, preprocessor = load_and_preprocess_data(sample_path)
        
        print(f"\nPreprocessing Results:")
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Training churn rate: {y_train.mean():.2%}")
        print(f"Test churn rate: {y_test.mean():.2%}")
        
        # Get feature information
        feature_info = preprocessor.get_feature_info()
        print(f"Total features: {feature_info['total_features']}")
        print(f"Numeric features: {feature_info['numeric_features_count']}")
        print(f"Categorical features: {feature_info['categorical_features_count']}")
        
    except FileNotFoundError:
        print(f"Sample file not found at {sample_path}")
        print("Please update the file path or ensure the data file exists.")
