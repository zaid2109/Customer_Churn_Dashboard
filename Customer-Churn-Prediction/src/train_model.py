"""
Model Training Script for Customer Churn Prediction

This script trains and evaluates multiple machine learning models for customer churn prediction,
performing hyperparameter tuning and selecting the best model.

Author: Customer Churn Prediction Project
Date: 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           roc_auc_score, roc_curve, confusion_matrix, classification_report)
import xgboost as xgb
import joblib
import warnings
from datetime import datetime
import os
import argparse

# Add the src directory to the path to import preprocessing
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import ChurnDataPreprocessor

warnings.filterwarnings('ignore')

class ChurnModelTrainer:
    """
    A comprehensive model training pipeline for customer churn prediction.
    """
    
    def __init__(self, model_save_dir="../models"):
        """
        Initialize the model trainer.
        
        Args:
            model_save_dir (str): Directory to save trained models
        """
        self.model_save_dir = model_save_dir
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.results = {}
        self.preprocessor = None
        
        # Create model directory if it doesn't exist
        os.makedirs(model_save_dir, exist_ok=True)
        
        # Define models to train
        self.model_configs = {
            'Logistic Regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l2']
                }
            },
            'Decision Tree': {
                'model': DecisionTreeClassifier(random_state=42),
                'params': {
                    'max_depth': [5, 10, 15],
                    'min_samples_split': [5, 10, 20]
                }
            },
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42, n_estimators=100),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 15, None],
                    'min_samples_split': [5, 10]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 5],
                    'learning_rate': [0.1, 0.2]
                }
            },
            'XGBoost': {
                'model': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 5],
                    'learning_rate': [0.1, 0.2],
                    'subsample': [0.8, 1.0]
                }
            }
        }
    
    def load_data(self, file_path):
        """
        Load and preprocess data for training.
        
        Args:
            file_path (str): Path to the raw data file
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print(f"Loading data from {file_path}...")
        
        # Load raw data
        df = pd.read_csv(file_path)
        print(f"Data loaded. Shape: {df.shape}")
        
        # Initialize preprocessor
        self.preprocessor = ChurnDataPreprocessor()
        
        # Split data before preprocessing to avoid data leakage
        train_df, test_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df['Churn']
        )
        
        # Fit preprocessor on training data
        X_train, y_train = self.preprocessor.fit(train_df, 'Churn')
        
        # Transform test data
        X_test, y_test = self.preprocessor.transform(test_df, 'Churn')
        
        print(f"Data preprocessing completed!")
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Training churn rate: {y_train.mean():.2%}")
        print(f"Test churn rate: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def train_models(self, X_train, X_test, y_train, y_test, tune_hyperparams=True):
        """
        Train multiple models and evaluate their performance.
        
        Args:
            X_train, X_test, y_train, y_test: Training and test data
            tune_hyperparams (bool): Whether to perform hyperparameter tuning
        """
        print("Training models...")
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for model_name, config in self.model_configs.items():
            print(f"\nTraining {model_name}...")
            
            model = config['model']
            
            if tune_hyperparams:
                # Perform hyperparameter tuning
                grid_search = GridSearchCV(
                    estimator=model,
                    param_grid=config['params'],
                    scoring='roc_auc',
                    cv=cv,
                    n_jobs=-1,
                    verbose=0
                )
                
                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_
                best_params = grid_search.best_params_
                cv_score = grid_search.best_score_
                
                print(f"  Best params: {best_params}")
                print(f"  CV ROC AUC: {cv_score:.4f}")
            else:
                # Use default parameters
                best_model = model
                best_model.fit(X_train, y_train)
                cv_score = cross_val_score(best_model, X_train, y_train, cv=cv, scoring='roc_auc').mean()
                best_params = model.get_params()
            
            # Make predictions
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_pred_proba),
                'cv_score': cv_score
            }
            
            # Store results
            self.models[model_name] = {
                'model': best_model,
                'best_params': best_params,
                'metrics': metrics,
                'predictions': {
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba
                }
            }
            
            self.results[model_name] = metrics
            
            print(f"  Test ROC AUC: {metrics['roc_auc']:.4f}")
            print(f"  Test Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Test Recall: {metrics['recall']:.4f}")
        
        # Select best model based on ROC AUC
        self.best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['roc_auc'])
        self.best_model = self.models[self.best_model_name]['model']
        
        print(f"\n🏆 Best model: {self.best_model_name}")
        print(f"   ROC AUC: {self.results[self.best_model_name]['roc_auc']:.4f}")
    
    def evaluate_models(self, X_test, y_test, save_plots=True):
        """
        Comprehensive evaluation of all trained models.
        
        Args:
            X_test, y_test: Test data
            save_plots (bool): Whether to save evaluation plots
        """
        print("\nComprehensive Model Evaluation...")
        
        # Create results comparison table
        results_df = pd.DataFrame(self.results).T
        results_df = results_df.sort_values('roc_auc', ascending=False)
        
        print("\nModel Performance Comparison:")
        print("=" * 80)
        print(results_df.round(4))
        
        if save_plots:
            self._save_evaluation_plots(results_df, X_test, y_test)
        
        return results_df
    
    def _save_evaluation_plots(self, results_df, X_test, y_test):
        """Save evaluation plots to files."""
        plot_dir = os.path.join(self.model_save_dir, 'plots')
        os.makedirs(plot_dir, exist_ok=True)
        
        # 1. Model comparison bar chart
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        colors = ['skyblue', 'lightgreen', 'salmon', 'gold', 'plum']
        
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax = axes[i]
            bars = ax.bar(results_df.index, results_df[metric], color=color, alpha=0.7)
            ax.set_title(f'{metric.upper()}', fontweight='bold')
            ax.set_ylabel('Score')
            ax.tick_params(axis='x', rotation=45)
            ax.set_ylim(0, 1)
            
            # Add value labels
            for bar, value in zip(bars, results_df[metric]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
        
        # Remove last subplot
        axes[-1].remove()
        
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. ROC curves for top 3 models
        top_models = results_df.head(3).index.tolist()
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, model_name in enumerate(top_models):
            y_pred_proba = self.models[model_name]['predictions']['y_pred_proba']
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = results_df.loc[model_name, 'roc_auc']
            
            axes[i].plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
            axes[i].plot([0, 1], [0, 1], 'k--', alpha=0.5)
            axes[i].set_xlabel('False Positive Rate')
            axes[i].set_ylabel('True Positive Rate')
            axes[i].set_title(f'{model_name} - ROC Curve', fontweight='bold')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Confusion matrices for top 3 models
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, model_name in enumerate(top_models):
            y_pred = self.models[model_name]['predictions']['y_pred']
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], 
                       square=True, cbar=False)
            axes[i].set_title(f'{model_name} - Confusion Matrix', fontweight='bold')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Evaluation plots saved to {plot_dir}")
    
    def save_models(self):
        """Save all trained models and related artifacts."""
        print("\nSaving models and artifacts...")
        
        # Save best model
        best_model_path = os.path.join(self.model_save_dir, 'churn_model.pkl')
        joblib.dump(self.best_model, best_model_path)
        
        # Save all models
        for model_name, model_info in self.models.items():
            model_path = os.path.join(self.model_save_dir, f'{model_name.lower().replace(" ", "_")}.pkl')
            joblib.dump(model_info['model'], model_path)
        
        # Save preprocessor
        preprocessor_path = os.path.join(self.model_save_dir, 'preprocessor.pkl')
        joblib.dump(self.preprocessor, preprocessor_path)
        
        # Save model results
        results_path = os.path.join(self.model_save_dir, 'training_results.pkl')
        joblib.dump(self.results, results_path)
        
        # Save model metadata
        metadata = {
            'best_model_name': self.best_model_name,
            'best_model_path': best_model_path,
            'training_date': datetime.now().isoformat(),
            'results': self.results,
            'model_configs': {name: config['params'] for name, config in self.model_configs.items()}
        }
        
        metadata_path = os.path.join(self.model_save_dir, 'model_metadata.pkl')
        joblib.dump(metadata, metadata_path)
        
        # Save results as CSV for easy viewing
        results_df = pd.DataFrame(self.results).T
        results_csv_path = os.path.join(self.model_save_dir, 'model_performance.csv')
        results_df.to_csv(results_csv_path)
        
        print(f"Models and artifacts saved to {self.model_save_dir}")
        print(f"Best model: {self.best_model_name}")
        print(f"Best model saved as: {best_model_path}")
    
    def generate_report(self, X_test, y_test):
        """Generate a comprehensive training report."""
        report_dir = os.path.join(self.model_save_dir, 'reports')
        os.makedirs(report_dir, exist_ok=True)
        
        report_path = os.path.join(report_dir, 'training_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("CUSTOMER CHURN PREDICTION - TRAINING REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Dataset information
            f.write("DATASET INFORMATION:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Test samples: {len(X_test)}\n")
            f.write(f"Features: {X_test.shape[1]}\n")
            f.write(f"Test churn rate: {y_test.mean():.2%}\n\n")
            
            # Model performance
            f.write("MODEL PERFORMANCE:\n")
            f.write("-" * 30 + "\n")
            results_df = pd.DataFrame(self.results).T.sort_values('roc_auc', ascending=False)
            f.write(results_df.round(4).to_string())
            f.write("\n\n")
            
            # Best model details
            f.write(f"BEST MODEL: {self.best_model_name}\n")
            f.write("-" * 30 + "\n")
            best_metrics = self.results[self.best_model_name]
            for metric, value in best_metrics.items():
                f.write(f"{metric}: {value:.4f}\n")
            f.write("\n")
            
            # Best model parameters
            f.write("BEST MODEL PARAMETERS:\n")
            f.write("-" * 30 + "\n")
            best_params = self.models[self.best_model_name]['best_params']
            for param, value in best_params.items():
                f.write(f"{param}: {value}\n")
            f.write("\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS:\n")
            f.write("-" * 30 + "\n")
            f.write("1. Deploy the best model for production use\n")
            f.write("2. Monitor model performance regularly\n")
            f.write("3. Retrain model quarterly with new data\n")
            f.write("4. Consider ensemble methods for improved performance\n")
            f.write("5. Focus on recall if catching churners is priority\n")
        
        print(f"Training report saved to {report_path}")
        return report_path


def main():
    """Main function to run the training pipeline."""
    parser = argparse.ArgumentParser(description='Train customer churn prediction models')
    parser.add_argument('--data_path', type=str, 
                       default='../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv',
                       help='Path to the training data')
    parser.add_argument('--model_dir', type=str, 
                       default='../models',
                       help='Directory to save trained models')
    parser.add_argument('--no_tuning', action='store_true',
                       help='Skip hyperparameter tuning')
    
    args = parser.parse_args()
    
    print("🚀 CUSTOMER CHURN PREDICTION MODEL TRAINING")
    print("=" * 60)
    
    # Initialize trainer
    trainer = ChurnModelTrainer(model_save_dir=args.model_dir)
    
    try:
        # Load and preprocess data
        X_train, X_test, y_train, y_test = trainer.load_data(args.data_path)
        
        # Train models
        trainer.train_models(X_train, X_test, y_train, y_test, tune_hyperparams=not args.no_tuning)
        
        # Evaluate models
        results_df = trainer.evaluate_models(X_test, y_test)
        
        # Save models and artifacts
        trainer.save_models()
        
        # Generate report
        report_path = trainer.generate_report(X_test, y_test)
        
        print("\n🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Best model: {trainer.best_model_name}")
        print(f"ROC AUC: {trainer.results[trainer.best_model_name]['roc_auc']:.4f}")
        print(f"Models saved to: {args.model_dir}")
        print(f"Report saved to: {report_path}")
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {str(e)}")
        raise


if __name__ == "__main__":
    main()
