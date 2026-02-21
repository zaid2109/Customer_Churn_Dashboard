#!/usr/bin/env python3
"""
Simple Deployment Script for Customer Churn Prediction API
This script sets up and runs the API server without Docker
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        'flask', 'flask-cors', 'flask-limiter', 'PyJWT', 
        'pandas', 'numpy', 'scikit-learn', 'xgboost', 'joblib',
        'python-dotenv', 'prometheus-client'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("Installing missing packages...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install'] + missing_packages)
        print("✅ Packages installed successfully")
    else:
        print("✅ All dependencies are installed")

def check_model_files():
    """Check if model files exist"""
    required_files = [
        'models/churn_model.pkl',
        'models/preprocessor.pkl'
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print(f"❌ Missing model files: {', '.join(missing_files)}")
        print("Please run the training script first: python src/train_model.py")
        return False
    else:
        print("✅ All model files are present")
        return True

def setup_environment():
    """Setup environment variables"""
    env_vars = {
        'ENVIRONMENT': 'production',
        'API_HOST': '0.0.0.0',
        'API_PORT': '5000',
        'LOG_LEVEL': 'INFO',
        'MODEL_PATH': 'models/churn_model.pkl',
        'PREPROCESSOR_PATH': 'models/preprocessor.pkl',
        'SECRET_KEY': 'your-secret-key-change-in-production',
        'CACHE_ENABLED': 'False',
        'RATE_LIMIT_STORAGE': 'memory://'
    }
    
    for key, value in env_vars.items():
        os.environ[key] = value
    
    print("✅ Environment variables set")

def start_api_server():
    """Start the API server"""
    print("🚀 Starting API server...")
    try:
        # Change to the correct directory
        os.chdir('src')
        
        # Start the API server
        subprocess.run([sys.executable, 'api.py'], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to start API server: {e}")
        return False
    except KeyboardInterrupt:
        print("\n🛑 API server stopped by user")
        return True

def main():
    """Main deployment function"""
    print("🔧 CUSTOMER CHURN PREDICTION API DEPLOYMENT")
    print("=" * 50)
    
    # Check dependencies
    check_dependencies()
    
    # Check model files
    if not check_model_files():
        sys.exit(1)
    
    # Setup environment
    setup_environment()
    
    # Start API server
    start_api_server()

if __name__ == "__main__":
    main()
