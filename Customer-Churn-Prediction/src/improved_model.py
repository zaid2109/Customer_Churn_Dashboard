"""
Improved Customer Churn Prediction Model
Addresses all key issues: Class Imbalance, Threshold Optimization, 
Business Cost Analysis, Feature Importance, and Cross Validation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier
import shap
import pickle
import warnings
warnings.filterwarnings('ignore')

class ImprovedChurnModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.optimal_threshold = 0.5
        self.cost_matrix = None
        self.shap_explainer = None
        
    def load_data(self, filepath):
        """Load and preprocess the churn dataset"""
        self.df = pd.read_csv(filepath)
        print(f"Dataset loaded: {self.df.shape}")
        print(f"Churn distribution:\n{self.df['Churn'].value_counts(normalize=True)}")
        return self.df
    
    def preprocess_data(self):
        """Comprehensive data preprocessing"""
        df = self.df.copy()
        
        # Handle missing values
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
        
        # Drop customer ID
        if 'customerID' in df.columns:
            df.drop('customerID', axis=1, inplace=True)
        
        # Encode categorical variables
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != 'Churn']
        
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le
        
        # Encode target variable
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        
        # Feature engineering
        df['AvgMonthlyCharges'] = df['TotalCharges'] / (df['tenure'] + 1)
        df['HasPhoneService'] = (df['PhoneService'] > 0).astype(int)
        df['HasMultipleLines'] = (df['MultipleLines'] > 0).astype(int)
        df['HasInternet'] = (df['InternetService'] > 0).astype(int)
        df['NumOnlineServices'] = (
            df['OnlineSecurity'] + df['OnlineBackup'] + 
            df['DeviceProtection'] + df['TechSupport']
        )
        
        self.feature_names = [col for col in df.columns if col != 'Churn']
        X = df[self.feature_names]
        y = df['Churn']
        
        return X, y
    
    def address_class_imbalance(self, X_train, y_train, method='smote'):
        """Handle class imbalance using multiple approaches"""
        print(f"Original class distribution: {np.bincount(y_train)}")
        
        if method == 'smote':
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        elif method == 'balanced_rf':
            # Use BalancedRandomForest which handles imbalance internally
            return X_train, y_train, 'balanced_rf'
        else:
            # Use class weights
            return X_train, y_train, 'class_weights'
        
        print(f"Resampled class distribution: {np.bincount(y_resampled)}")
        return X_resampled, y_resampled, method
    
    def train_model(self, X, y, test_size=0.2, balance_method='smote'):
        """Train model with cross-validation and proper evaluation"""
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Handle class imbalance
        if balance_method == 'balanced_rf':
            X_train_res, y_train_res, method = self.address_class_imbalance(
                X_train_scaled, y_train, 'balanced_rf'
            )
            self.model = BalancedRandomForestClassifier(
                n_estimators=100, random_state=42, sampling_strategy='auto'
            )
        else:
            X_train_res, y_train_res, method = self.address_class_imbalance(
                X_train_scaled, y_train, balance_method
            )
            self.model = RandomForestClassifier(
                n_estimators=100, random_state=42, class_weight='balanced'
            )
        
        # Train model
        self.model.fit(X_train_res, y_train_res)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train_res, y_train_res, 
            cv=StratifiedKFold(n_splits=5), scoring='roc_auc'
        )
        print(f"Cross-validation AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        # Find optimal threshold
        self.optimize_threshold(X_test_scaled, y_test)
        
        # Evaluate model
        self.evaluate_model(X_test_scaled, y_test, method)
        
        # Generate SHAP explanations
        self.generate_shap_explanations(X_train_scaled)
        
        return X_test_scaled, y_test
    
    def optimize_threshold(self, X_test, y_test):
        """Find optimal threshold based on business costs"""
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Define business cost matrix
        # Cost of False Negative (missing churn) = 3
        # Cost of False Positive (contacting loyal customer) = 1
        # Cost of True predictions = 0
        self.cost_matrix = np.array([[0, 1], [3, 0]])  # [TN, FP; FN, TP]
        
        thresholds = np.arange(0.1, 0.9, 0.01)
        costs = []
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            cost = tn * self.cost_matrix[0,0] + fp * self.cost_matrix[0,1] + \
                   fn * self.cost_matrix[1,0] + tp * self.cost_matrix[1,1]
            costs.append(cost)
        
        optimal_idx = np.argmin(costs)
        self.optimal_threshold = thresholds[optimal_idx]
        
        print(f"Optimal threshold: {self.optimal_threshold:.3f}")
        print(f"Minimum cost: ${costs[optimal_idx]:.0f}")
        
        # Plot threshold optimization
        plt.figure(figsize=(10, 6))
        plt.plot(thresholds, costs, 'b-', linewidth=2)
        plt.axvline(x=self.optimal_threshold, color='r', linestyle='--', 
                   label=f'Optimal Threshold = {self.optimal_threshold:.3f}')
        plt.xlabel('Threshold')
        plt.ylabel('Business Cost ($)')
        plt.title('Threshold Optimization Based on Business Costs')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('threshold_optimization.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate_model(self, X_test, y_test, method):
        """Comprehensive model evaluation"""
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= self.optimal_threshold).astype(int)
        
        # Basic metrics
        print(f"\nModel Evaluation (using optimal threshold: {self.optimal_threshold:.3f})")
        print("="*60)
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'])
        plt.title(f'Confusion Matrix (Threshold: {self.optimal_threshold:.3f})')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Business metrics
        tn, fp, fn, tp = cm.ravel()
        total_cost = tn * self.cost_matrix[0,0] + fp * self.cost_matrix[0,1] + \
                     fn * self.cost_matrix[1,0] + tp * self.cost_matrix[1,1]
        
        recall = tp / (tp + fn)  # Important for churn
        precision = tp / (tp + fp)
        
        print(f"\nBusiness Metrics:")
        print(f"Recall (Catch Churn): {recall:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Total Business Cost: ${total_cost:.0f}")
        print(f"Cost per Customer: ${total_cost/len(y_test):.2f}")
    
    def generate_shap_explanations(self, X_sample):
        """Generate SHAP values for feature importance"""
        # Use a subset of data for SHAP (for performance)
        sample_size = min(100, len(X_sample))
        X_sample_shap = X_sample[:sample_size]
        
        # Create SHAP explainer
        self.shap_explainer = shap.TreeExplainer(self.model)
        shap_values = self.shap_explainer.shap_values(X_sample_shap)
        
        # If binary classification, shap_values is a list [class0, class1]
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Use positive class (churn)
        
        # Summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample_shap, 
                         feature_names=self.feature_names,
                         plot_type="bar", show=False)
        plt.title('Feature Importance (SHAP Values)')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Detailed summary plot
        shap.summary_plot(shap_values, X_sample_shap, 
                         feature_names=self.feature_names,
                         show=False)
        plt.title('Feature Impact on Churn (SHAP)')
        plt.tight_layout()
        plt.savefig('shap_summary.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return shap_values
    
    def predict_churn_risk(self, customer_data):
        """Predict churn risk for individual customers"""
        # Preprocess customer data
        customer_df = pd.DataFrame([customer_data])
        
        # Apply same preprocessing
        for col, le in self.label_encoders.items():
            if col in customer_df.columns:
                customer_df[col] = le.transform(customer_df[col])
        
        # Ensure all features are present
        for feature in self.feature_names:
            if feature not in customer_df.columns:
                customer_df[feature] = 0
        
        customer_df = customer_df[self.feature_names]
        
        # Scale and predict
        customer_scaled = self.scaler.transform(customer_df)
        churn_proba = self.model.predict_proba(customer_scaled)[0, 1]
        churn_prediction = int(churn_proba >= self.optimal_threshold)
        
        return {
            'churn_probability': churn_proba,
            'churn_prediction': churn_prediction,
            'risk_level': 'High' if churn_proba > 0.7 else 'Medium' if churn_proba > 0.3 else 'Low'
        }
    
    def save_model(self, model_path='models/improved_churn_model.pkl'):
        """Save the improved model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'optimal_threshold': self.optimal_threshold,
            'cost_matrix': self.cost_matrix
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Improved model saved to {model_path}")
    
    def load_model(self, model_path='models/improved_churn_model.pkl'):
        """Load the improved model"""
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        self.optimal_threshold = model_data['optimal_threshold']
        self.cost_matrix = model_data['cost_matrix']
        
        print(f"Improved model loaded from {model_path}")

def main():
    """Main execution function"""
    # Initialize model
    churn_model = ImprovedChurnModel()
    
    # Load and preprocess data
    df = churn_model.load_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    X, y = churn_model.preprocess_data()
    
    # Train model with all improvements
    print("Training improved churn model...")
    X_test, y_test = churn_model.train_model(X, y, balance_method='smote')
    
    # Save model
    churn_model.save_model()
    
    # Example prediction
    sample_customer = X_test.iloc[0].to_dict()
    prediction = churn_model.predict_churn_risk(sample_customer)
    print(f"\nSample prediction: {prediction}")
    
    print("\n✅ Model improvements completed!")
    print("📊 Generated visualizations:")
    print("   - threshold_optimization.png")
    print("   - confusion_matrix.png") 
    print("   - roc_curve.png")
    print("   - feature_importance.png")
    print("   - shap_summary.png")

if __name__ == "__main__":
    main()
