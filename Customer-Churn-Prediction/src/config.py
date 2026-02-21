"""
Configuration Management for Customer Churn Prediction

This module handles all configuration settings for the application,
including model paths, database connections, logging, and API settings.

Author: Customer Churn Prediction Project
Date: 2026
"""

import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict, field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class DatabaseConfig:
    """Database configuration settings."""
    host: str = os.getenv('DB_HOST', 'localhost')
    port: int = int(os.getenv('DB_PORT', '5432'))
    database: str = os.getenv('DB_NAME', 'churn_db')
    username: str = os.getenv('DB_USER', 'postgres')
    password: str = os.getenv('DB_PASSWORD', '')
    ssl_mode: str = os.getenv('DB_SSL_MODE', 'prefer')
    
    @property
    def connection_string(self) -> str:
        """Generate database connection string."""
        return f"postgresql://{self.username}:{self.password}@{self.host}:{self.port}/{self.database}"


@dataclass
class ModelConfig:
    """Model configuration settings."""
    model_path: str = os.getenv('MODEL_PATH', 'models/churn_model.pkl')
    preprocessor_path: str = os.getenv('PREPROCESSOR_PATH', 'models/preprocessor.pkl')
    threshold: float = float(os.getenv('PREDICTION_THRESHOLD', '0.5'))
    model_version: str = os.getenv('MODEL_VERSION', '1.0.0')
    feature_columns_path: str = os.getenv('FEATURE_COLUMNS_PATH', '../models/feature_columns.pkl')
    
    # Model training settings
    test_size: float = float(os.getenv('TEST_SIZE', '0.2'))
    random_state: int = int(os.getenv('RANDOM_STATE', '42'))
    cv_folds: int = int(os.getenv('CV_FOLDS', '5'))
    
    # Hyperparameter settings
    max_hyperparameter_trials: int = int(os.getenv('MAX_HYPERPARAMETER_TRIALS', '50'))
    hyperparameter_timeout: int = int(os.getenv('HYPERPARAMETER_TIMEOUT', '1800'))  # 30 minutes


@dataclass
class APIConfig:
    """API configuration settings."""
    host: str = os.getenv('API_HOST', '0.0.0.0')
    port: int = int(os.getenv('API_PORT', '5000'))
    debug: bool = os.getenv('API_DEBUG', 'False').lower() == 'true'
    workers: int = int(os.getenv('API_WORKERS', '4'))
    timeout: int = int(os.getenv('API_TIMEOUT', '30'))
    
    # Rate limiting
    rate_limit: str = os.getenv('RATE_LIMIT', '100/minute')
    rate_limit_storage: str = os.getenv('RATE_LIMIT_STORAGE', 'memory://')
    
    # Security
    secret_key: str = os.getenv('SECRET_KEY', 'your-secret-key-change-in-production')
    cors_origins: str = os.getenv('CORS_ORIGINS', '*')
    
    # API Keys
    require_api_key: bool = os.getenv('REQUIRE_API_KEY', 'False').lower() == 'true'
    api_keys: list = field(default_factory=lambda: os.getenv('API_KEYS', '').split(',') if os.getenv('API_KEYS') else [])


@dataclass
class LoggingConfig:
    """Logging configuration settings."""
    level: str = os.getenv('LOG_LEVEL', 'INFO')
    format: str = os.getenv('LOG_FORMAT', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_path: str = os.getenv('LOG_FILE_PATH', '../logs/app.log')
    max_file_size: int = int(os.getenv('LOG_MAX_FILE_SIZE', '10485760'))  # 10MB
    backup_count: int = int(os.getenv('LOG_BACKUP_COUNT', '5'))
    
    # Structured logging
    json_logs: bool = os.getenv('JSON_LOGS', 'False').lower() == 'true'
    
    # External logging
    enable_cloudwatch: bool = os.getenv('ENABLE_CLOUDWATCH', 'False').lower() == 'true'
    cloudwatch_group: str = os.getenv('CLOUDWATCH_GROUP', 'churn-prediction')
    cloudwatch_region: str = os.getenv('CLOUDWATCH_REGION', 'us-east-1')


@dataclass
class MonitoringConfig:
    """Monitoring and metrics configuration."""
    enable_metrics: bool = os.getenv('ENABLE_METRICS', 'True').lower() == 'true'
    metrics_port: int = int(os.getenv('METRICS_PORT', '8000'))
    
    # Prometheus
    prometheus_enabled: bool = os.getenv('PROMETHEUS_ENABLED', 'True').lower() == 'true'
    prometheus_port: int = int(os.getenv('PROMETHEUS_PORT', '9090'))
    
    # Health checks
    health_check_interval: int = int(os.getenv('HEALTH_CHECK_INTERVAL', '60'))
    
    # Alerting
    alert_webhook_url: str = os.getenv('ALERT_WEBHOOK_URL', '')
    alert_thresholds: Dict[str, float] = field(default_factory=lambda: {
        'error_rate': float(os.getenv('ERROR_RATE_THRESHOLD', '0.05')),
        'response_time': float(os.getenv('RESPONSE_TIME_THRESHOLD', '2.0')),
        'memory_usage': float(os.getenv('MEMORY_USAGE_THRESHOLD', '0.8'))
    })


@dataclass
class CacheConfig:
    """Caching configuration."""
    enabled: bool = os.getenv('CACHE_ENABLED', 'True').lower() == 'true'
    type: str = os.getenv('CACHE_TYPE', 'redis')  # redis, memcached, simple
    host: str = os.getenv('CACHE_HOST', 'localhost')
    port: int = int(os.getenv('CACHE_PORT', '6379'))
    db: int = int(os.getenv('CACHE_DB', '0'))
    password: str = os.getenv('CACHE_PASSWORD', '')
    ttl: int = int(os.getenv('CACHE_TTL', '3600'))  # 1 hour
    
    # Cache keys
    prediction_cache_key: str = os.getenv('PREDICTION_CACHE_KEY', 'prediction:{customer_id}')
    model_cache_key: str = os.getenv('MODEL_CACHE_KEY', 'model:{version}')


@dataclass
class SecurityConfig:
    """Security configuration."""
    encryption_key: str = os.getenv('ENCRYPTION_KEY', '')
    enable_encryption: bool = os.getenv('ENABLE_ENCRYPTION', 'False').lower() == 'true'
    
    # Input validation
    max_request_size: int = int(os.getenv('MAX_REQUEST_SIZE', '1048576'))  # 1MB
    max_batch_size: int = int(os.getenv('MAX_BATCH_SIZE', '1000'))
    
    # Authentication
    jwt_secret_key: str = os.getenv('JWT_SECRET_KEY', 'jwt-secret-key')
    jwt_expiration: int = int(os.getenv('JWT_EXPIRATION', '3600'))  # 1 hour


class Config:
    """Main configuration class that aggregates all configuration sections."""
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_file: Path to configuration file (JSON or YAML)
        """
        self.database = DatabaseConfig()
        self.model = ModelConfig()
        self.api = APIConfig()
        self.logging = LoggingConfig()
        self.monitoring = MonitoringConfig()
        self.cache = CacheConfig()
        self.security = SecurityConfig()
        
        # Load from file if provided
        if config_file and os.path.exists(config_file):
            self.load_from_file(config_file)
        
        # Validate configuration
        self.validate()
    
    def load_from_file(self, config_file: str):
        """Load configuration from file."""
        file_path = Path(config_file)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        
        with open(file_path, 'r') as f:
            if file_path.suffix.lower() in ['.yaml', '.yml']:
                config_data = yaml.safe_load(f)
            elif file_path.suffix.lower() == '.json':
                config_data = json.load(f)
            else:
                raise ValueError(f"Unsupported configuration file format: {file_path.suffix}")
        
        # Update configuration sections
        for section_name, section_config in config_data.items():
            if hasattr(self, section_name):
                section = getattr(self, section_name)
                for key, value in section_config.items():
                    if hasattr(section, key):
                        setattr(section, key, value)
    
    def validate(self):
        """Validate configuration settings."""
        errors = []
        
        # Validate model paths
        model_path = os.path.abspath(self.model.model_path)
        preprocessor_path = os.path.abspath(self.model.preprocessor_path)
        
        if not os.path.exists(model_path):
            errors.append(f"Model file not found: {model_path}")
        
        if not os.path.exists(preprocessor_path):
            errors.append(f"Preprocessor file not found: {preprocessor_path}")
        
        # Validate threshold
        if not 0 <= self.model.threshold <= 1:
            errors.append("Prediction threshold must be between 0 and 1")
        
        # Validate API settings
        if not 1 <= self.api.port <= 65535:
            errors.append("API port must be between 1 and 65535")
        
        # Validate logging directory
        log_dir = os.path.dirname(self.logging.file_path)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        # Validate security settings
        if self.security.enable_encryption and not self.security.encryption_key:
            errors.append("Encryption key is required when encryption is enabled")
        
        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(errors))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'database': asdict(self.database),
            'model': asdict(self.model),
            'api': asdict(self.api),
            'logging': asdict(self.logging),
            'monitoring': asdict(self.monitoring),
            'cache': asdict(self.cache),
            'security': asdict(self.security)
        }
    
    def save_to_file(self, config_file: str):
        """Save configuration to file."""
        file_path = Path(config_file)
        config_dict = self.to_dict()
        
        with open(file_path, 'w') as f:
            if file_path.suffix.lower() in ['.yaml', '.yml']:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
            elif file_path.suffix.lower() == '.json':
                json.dump(config_dict, f, indent=2)
            else:
                raise ValueError(f"Unsupported configuration file format: {file_path.suffix}")
    
    def get_environment(self) -> str:
        """Get current environment."""
        return os.getenv('ENVIRONMENT', 'development')
    
    def is_production(self) -> bool:
        """Check if running in production."""
        return self.get_environment().lower() == 'production'
    
    def is_development(self) -> bool:
        """Check if running in development."""
        return self.get_environment().lower() == 'development'


# Global configuration instance
config = Config()


def get_config() -> Config:
    """Get global configuration instance."""
    return config


def reload_config(config_file: Optional[str] = None):
    """Reload configuration."""
    global config
    config = Config(config_file)


def create_sample_config(output_path: str = 'config.yaml'):
    """Create a sample configuration file."""
    sample_config = Config()
    sample_config.save_to_file(output_path)
    print(f"Sample configuration created at: {output_path}")


if __name__ == "__main__":
    # Create sample configuration file
    create_sample_config()
    
    # Print current configuration
    print("Current Configuration:")
    print(json.dumps(config.to_dict(), indent=2))
