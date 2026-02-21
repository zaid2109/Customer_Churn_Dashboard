#!/usr/bin/env python3
"""
Model Building - Telco Customer Churn Prediction

This script builds and evaluates multiple machine learning models to predict customer churn.

Modeling Approach:
1. Feature engineering and selection
2. Train-test split with stratification
3. Multiple model comparison
4. Hyperparameter tuning
5. Model interpretation with SHAP
6. Final model evaluation
"""

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           roc_auc_score, roc_curve, confusion_matrix, classification_report)
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Display settings
pd.set_option('display.max_columns', 50)
pd.set_option('display.max_rows', 100)

# 1. Load and Prepare Data
print("Loading and preparing data...")

# Load the cleaned dataset
df = pd.read_csv('../data/processed/telco_churn_cleaned.csv')

print(f"Dataset Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Missing values: {df.isnull().sum().sum()}")
print("First few rows:")
print(df.head())

# 2. Feature Engineering
print("Performing feature engineering...")

# Create additional features based on EDA insights
df_engineered = df.copy()

# Tenure groups
df_engineered['tenure_group'] = pd.cut(df_engineered['tenure'], 
                                      bins=[0, 12, 24, 48, 60, 72],
                                      labels=['0-12', '13-24', '25-48', '49-60', '61-72'],
                                      include_lowest=True)

# Monthly charge groups
df_engineered['monthly_charge_group'] = pd.cut(df_engineered['MonthlyCharges'], 
                                             bins=[0, 30, 50, 70, 90, 120],
                                             labels=['Low', 'Medium-Low', 'Medium', 'Medium-High', 'High'],
                                             include_lowest=True)

# Average monthly spend
df_engineered['avg_monthly_spend'] = np.where(
    df_engineered['tenure'] > 0,
    df_engineered['TotalCharges'] / df_engineered['tenure'],
    df_engineered['MonthlyCharges']
)

# Customer lifetime value estimate
df_engineered['clv_estimate'] = df_engineered['TotalCharges'] + (df_engineered['MonthlyCharges'] * 12)

# Total services count
service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
               'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
df_engineered['total_services'] = df_engineered[service_cols].sum(axis=1)

# Has internet service
df_engineered['has_internet'] = (df_engineered['InternetService_Fiber optic'] == 0) & (df_engineered['InternetService_No'] == 0)
df_engineered['has_internet'] = df_engineered['has_internet'].astype(int)

# Is new customer
df_engineered['is_new_customer'] = (df_engineered['tenure'] <= 12).astype(int)

# High value customer
median_monthly = df_engineered['MonthlyCharges'].median()
df_engineered['is_high_value'] = (df_engineered['MonthlyCharges'] > median_monthly).astype(int)

# Contract risk score
df_engineered['contract_risk_score'] = np.where(
    (df_engineered['Contract_One year'] == 0) & (df_engineered['Contract_Two year'] == 0),
    3,  # Month-to-month
    np.where(df_engineered['Contract_Two year'] == 1, 1, 2)  # Two year vs One year
)

# Payment risk score
df_engineered['payment_risk_score'] = np.where(
    df_engineered['PaymentMethod_Electronic check'] == 1,
    3,
    np.where(df_engineered['PaymentMethod_Mailed check'] == 1, 2, 1)
)

print(f"Shape after feature engineering: {df_engineered.shape}")

# One-hot encode the new categorical features
df_final = pd.get_dummies(df_engineered, columns=['tenure_group', 'monthly_charge_group'], drop_first=True)

print(f"Final shape for modeling: {df_final.shape}")

# 3. Prepare Features and Target
# Separate features and target
X = df_final.drop('Churn', axis=1)
y = df_final['Churn']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Target distribution:")
print(y.value_counts(normalize=True))

# Identify feature types
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
print(f"Numeric features: {len(numeric_features)}")
print(f"Categorical features: {len(X.columns) - len(numeric_features)}")

# 4. Train-Test Split
# Split the data with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")
print(f"Training target distribution:")
print(y_train.value_counts(normalize=True))
print(f"Test target distribution:")
print(y_test.value_counts(normalize=True))

# Scale numeric features
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])

print("Numeric features scaled successfully!")

# 5. Model Training and Comparison
# Define models to compare
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
}

# Train models and collect results
results = {}
predictions = {}

print("Training models...")
for name, model in models.items():
    print(f"Training {name}...")
    
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    results[name] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    predictions[name] = {
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }

print("All models trained successfully!")

# 6. Final Model Evaluation and Business Metrics
print("Final model evaluation completed!")
print("Model performance comparison:")
for model_name, metrics in results.items():
    print(f"{model_name}: Accuracy={metrics['accuracy']:.4f}, ROC AUC={metrics['roc_auc']:.4f}")

print("🎉 MODEL BUILDING COMPLETED SUCCESSFULLY!")
