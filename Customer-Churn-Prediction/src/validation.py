"""
Data Validation and Error Handling for Customer Churn Prediction

This module provides comprehensive data validation, error handling, and
input sanitization for the churn prediction application.

Author: Customer Churn Prediction Project
Date: 2026
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from dataclasses import dataclass
from enum import Enum
import re
from datetime import datetime
import json

from src.config import get_config
from src.logger import get_logger

logger = get_logger()


class ValidationLevel(Enum):
    """Validation severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationResult:
    """Result of data validation."""
    is_valid: bool
    level: ValidationLevel
    message: str
    field: Optional[str] = None
    value: Optional[Any] = None
    suggestion: Optional[str] = None


@dataclass
class ValidationError:
    """Custom validation error."""
    code: str
    message: str
    field: Optional[str] = None
    value: Optional[Any] = None
    suggestions: Optional[List[str]] = None


class DataValidator:
    """Validates customer data for churn prediction."""
    
    def __init__(self):
        """Initialize data validator."""
        self.config = get_config()
        
        # Define expected data types and constraints
        self.schema = {
            'customerID': {
                'type': str,
                'required': False,
                'pattern': r'^[A-Za-z0-9_-]+$',
                'max_length': 50
            },
            'gender': {
                'type': str,
                'required': True,
                'allowed_values': ['Male', 'Female'],
                'case_sensitive': False
            },
            'SeniorCitizen': {
                'type': int,
                'required': True,
                'allowed_values': [0, 1]
            },
            'Partner': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No'],
                'case_sensitive': False
            },
            'Dependents': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No'],
                'case_sensitive': False
            },
            'tenure': {
                'type': (int, float),
                'required': True,
                'min_value': 0,
                'max_value': 120
            },
            'PhoneService': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No'],
                'case_sensitive': False
            },
            'MultipleLines': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No', 'No phone service'],
                'case_sensitive': False
            },
            'InternetService': {
                'type': str,
                'required': True,
                'allowed_values': ['DSL', 'Fiber optic', 'No'],
                'case_sensitive': False
            },
            'OnlineSecurity': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No', 'No internet service'],
                'case_sensitive': False
            },
            'OnlineBackup': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No', 'No internet service'],
                'case_sensitive': False
            },
            'DeviceProtection': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No', 'No internet service'],
                'case_sensitive': False
            },
            'TechSupport': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No', 'No internet service'],
                'case_sensitive': False
            },
            'StreamingTV': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No', 'No internet service'],
                'case_sensitive': False
            },
            'StreamingMovies': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No', 'No internet service'],
                'case_sensitive': False
            },
            'Contract': {
                'type': str,
                'required': True,
                'allowed_values': ['Month-to-month', 'One year', 'Two year'],
                'case_sensitive': False
            },
            'PaperlessBilling': {
                'type': str,
                'required': True,
                'allowed_values': ['Yes', 'No'],
                'case_sensitive': False
            },
            'PaymentMethod': {
                'type': str,
                'required': True,
                'allowed_values': [
                    'Electronic check', 'Mailed check', 
                    'Bank transfer (automatic)', 'Credit card (automatic)'
                ],
                'case_sensitive': False
            },
            'MonthlyCharges': {
                'type': (int, float),
                'required': True,
                'min_value': 0,
                'max_value': 1000
            },
            'TotalCharges': {
                'type': (int, float, str),
                'required': True,
                'min_value': 0,
                'max_value': 100000,
                'allow_string_numeric': True
            }
        }
    
    def validate_single_record(self, data: Dict[str, Any]) -> List[ValidationResult]:
        """
        Validate a single customer record.
        
        Args:
            data: Customer data dictionary
            
        Returns:
            List of validation results
        """
        results = []
        
        # Check required fields
        missing_fields = []
        for field_name, field_schema in self.schema.items():
            if field_schema.get('required', True) and field_name not in data:
                missing_fields.append(field_name)
        
        if missing_fields:
            results.append(ValidationResult(
                is_valid=False,
                level=ValidationLevel.ERROR,
                message=f"Missing required fields: {', '.join(missing_fields)}",
                suggestion=f"Add the following fields: {', '.join(missing_fields)}"
            ))
        
        # Validate each field
        for field_name, value in data.items():
            if field_name in self.schema:
                field_results = self._validate_field(field_name, value, self.schema[field_name])
                results.extend(field_results)
            else:
                results.append(ValidationResult(
                    is_valid=True,
                    level=ValidationLevel.WARNING,
                    message=f"Unknown field: {field_name}",
                    field=field_name,
                    value=value,
                    suggestion="This field will be ignored"
                ))
        
        # Business logic validation
        business_results = self._validate_business_logic(data)
        results.extend(business_results)
        
        return results
    
    def validate_batch(self, data_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate a batch of customer records.
        
        Args:
            data_list: List of customer data dictionaries
            
        Returns:
            Dictionary with validation summary and detailed results
        """
        if len(data_list) > self.config.security.max_batch_size:
            return {
                'is_valid': False,
                'error': f"Batch size exceeds maximum allowed: {self.config.security.max_batch_size}",
                'summary': {'total_records': len(data_list), 'valid_records': 0}
            }
        
        all_results = []
        valid_count = 0
        
        for i, record in enumerate(data_list):
            record_results = self.validate_single_record(record)
            
            # Check if record is valid (no ERROR level results)
            is_valid = not any(r.level == ValidationLevel.ERROR for r in record_results)
            if is_valid:
                valid_count += 1
            
            all_results.append({
                'record_index': i,
                'is_valid': is_valid,
                'results': record_results
            })
        
        return {
            'is_valid': valid_count > 0,
            'summary': {
                'total_records': len(data_list),
                'valid_records': valid_count,
                'invalid_records': len(data_list) - valid_count,
                'validation_rate': valid_count / len(data_list) if data_list else 0
            },
            'detailed_results': all_results
        }
    
    def _validate_field(self, field_name: str, value: Any, schema: Dict[str, Any]) -> List[ValidationResult]:
        """Validate a single field against its schema."""
        results = []
        
        # Type validation
        expected_type = schema['type']
        if isinstance(expected_type, tuple):
            if not isinstance(value, expected_type):
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.ERROR,
                    message=f"Invalid type for {field_name}: expected {expected_type}, got {type(value)}",
                    field=field_name,
                    value=value,
                    suggestion=f"Convert value to one of: {expected_type}"
                ))
        else:
            if not isinstance(value, expected_type):
                # Check if string numeric is allowed
                if (schema.get('allow_string_numeric', False) and 
                    isinstance(value, str) and 
                    value.replace('.', '').replace('-', '').isdigit()):
                    pass  # Valid string numeric
                else:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.ERROR,
                        message=f"Invalid type for {field_name}: expected {expected_type}, got {type(value)}",
                        field=field_name,
                        value=value,
                        suggestion=f"Convert value to {expected_type}"
                    ))
                    return results
        
        # Pattern validation
        if 'pattern' in schema and isinstance(value, str):
            if not re.match(schema['pattern'], value):
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.ERROR,
                    message=f"Invalid format for {field_name}",
                    field=field_name,
                    value=value,
                    suggestion=f"Value must match pattern: {schema['pattern']}"
                ))
        
        # Length validation
        if 'max_length' in schema and isinstance(value, str):
            if len(value) > schema['max_length']:
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.ERROR,
                    message=f"{field_name} exceeds maximum length of {schema['max_length']}",
                    field=field_name,
                    value=value,
                    suggestion=f"Reduce length to {schema['max_length']} characters or less"
                ))
        
        # Allowed values validation
        if 'allowed_values' in schema:
            allowed_values = schema['allowed_values']
            case_sensitive = schema.get('case_sensitive', True)
            
            if case_sensitive:
                if value not in allowed_values:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.ERROR,
                        message=f"Invalid value for {field_name}: {value}",
                        field=field_name,
                        value=value,
                        suggestion=f"Use one of: {', '.join(allowed_values)}"
                    ))
            else:
                if str(value).lower() not in [v.lower() for v in allowed_values]:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.ERROR,
                        message=f"Invalid value for {field_name}: {value}",
                        field=field_name,
                        value=value,
                        suggestion=f"Use one of: {', '.join(allowed_values)}"
                    ))
        
        # Range validation
        if 'min_value' in schema or 'max_value' in schema:
            try:
                numeric_value = float(value)
                
                if 'min_value' in schema and numeric_value < schema['min_value']:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.ERROR,
                        message=f"{field_name} is below minimum value of {schema['min_value']}",
                        field=field_name,
                        value=value,
                        suggestion=f"Use value >= {schema['min_value']}"
                    ))
                
                if 'max_value' in schema and numeric_value > schema['max_value']:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.ERROR,
                        message=f"{field_name} exceeds maximum value of {schema['max_value']}",
                        field=field_name,
                        value=value,
                        suggestion=f"Use value <= {schema['max_value']}"
                    ))
                    
            except (ValueError, TypeError):
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.ERROR,
                    message=f"{field_name} must be a numeric value",
                    field=field_name,
                    value=value,
                    suggestion="Provide a numeric value"
                ))
        
        return results
    
    def _validate_business_logic(self, data: Dict[str, Any]) -> List[ValidationResult]:
        """Validate business logic rules."""
        results = []
        
        # Validate tenure and TotalCharges relationship
        if 'tenure' in data and 'TotalCharges' in data:
            try:
                tenure = float(data['tenure'])
                total_charges = float(str(data['TotalCharges']).replace(' ', ''))
                
                if tenure == 0 and total_charges > 0:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.WARNING,
                        message="Customer with 0 tenure has positive total charges",
                        field='TotalCharges',
                        value=total_charges,
                        suggestion="Verify tenure and total charges values"
                    ))
                
                if tenure > 0 and total_charges == 0:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.WARNING,
                        message="Customer with positive tenure has 0 total charges",
                        field='TotalCharges',
                        value=total_charges,
                        suggestion="Verify total charges calculation"
                    ))
                
            except (ValueError, TypeError):
                pass
        
        # Validate service dependencies
        if data.get('PhoneService') == 'No':
            if data.get('MultipleLines') not in ['No phone service', None]:
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.ERROR,
                    message="Customer without phone service cannot have multiple lines",
                    field='MultipleLines',
                    value=data.get('MultipleLines'),
                    suggestion="Set MultipleLines to 'No phone service'"
                ))
        
        if data.get('InternetService') == 'No':
            internet_services = [
                'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                'TechSupport', 'StreamingTV', 'StreamingMovies'
            ]
            
            for service in internet_services:
                if data.get(service) not in ['No internet service', None]:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.ERROR,
                        message=f"Customer without internet service cannot have {service}",
                        field=service,
                        value=data.get(service),
                        suggestion=f"Set {service} to 'No internet service'"
                    ))
        
        # Validate charge relationships
        if 'MonthlyCharges' in data and 'TotalCharges' in data:
            try:
                monthly_charges = float(data['MonthlyCharges'])
                total_charges = float(str(data['TotalCharges']).replace(' ', ''))
                
                if monthly_charges > 0 and total_charges > 0:
                    avg_monthly = total_charges / max(float(data.get('tenure', 1)), 1)
                    
                    if avg_monthly > monthly_charges * 2:
                        results.append(ValidationResult(
                            is_valid=False,
                            level=ValidationLevel.WARNING,
                            message="Average monthly charge is much higher than current monthly charge",
                            field='TotalCharges',
                            value=total_charges,
                            suggestion="Verify charge calculations"
                        ))
                        
            except (ValueError, TypeError, ZeroDivisionError):
                pass
        
        return results


class ErrorHandler:
    """Handles errors and provides meaningful error responses."""
    
    def __init__(self):
        """Initialize error handler."""
        self.logger = get_logger()
        
        # Error code mappings
        self.error_codes = {
            'VALIDATION_ERROR': (400, 'Validation failed'),
            'DATA_FORMAT_ERROR': (400, 'Invalid data format'),
            'MISSING_REQUIRED_FIELD': (400, 'Missing required field'),
            'INVALID_VALUE': (400, 'Invalid field value'),
            'MODEL_NOT_FOUND': (404, 'Model not found'),
            'PREPROCESSOR_ERROR': (500, 'Data preprocessing failed'),
            'PREDICTION_ERROR': (500, 'Prediction failed'),
            'RATE_LIMIT_EXCEEDED': (429, 'Rate limit exceeded'),
            'INTERNAL_ERROR': (500, 'Internal server error'),
            'SERVICE_UNAVAILABLE': (503, 'Service unavailable')
        }
    
    def handle_validation_error(self, validation_results: List[ValidationResult]) -> Dict[str, Any]:
        """Handle validation errors and create response."""
        error_messages = []
        field_errors = {}
        
        for result in validation_results:
            if result.level == ValidationLevel.ERROR:
                error_messages.append(result.message)
                if result.field:
                    if result.field not in field_errors:
                        field_errors[result.field] = []
                    field_errors[result.field].append({
                        'message': result.message,
                        'suggestion': result.suggestion,
                        'value': result.value
                    })
        
        return {
            'error': {
                'code': 'VALIDATION_ERROR',
                'message': 'Data validation failed',
                'details': error_messages,
                'field_errors': field_errors
            },
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def handle_prediction_error(self, error: Exception, customer_id: str = None) -> Dict[str, Any]:
        """Handle prediction errors."""
        error_type = type(error).__name__
        
        if error_type == 'ValueError':
            error_code = 'DATA_FORMAT_ERROR'
            message = 'Invalid data format provided'
        elif error_type == 'KeyError':
            error_code = 'MISSING_REQUIRED_FIELD'
            message = 'Missing required field in data'
        elif error_type == 'FileNotFoundError':
            error_code = 'MODEL_NOT_FOUND'
            message = 'Model file not found'
        else:
            error_code = 'PREDICTION_ERROR'
            message = 'Prediction processing failed'
        
        self.logger.error(
            f"Prediction error: {message}",
            error_code=error_code,
            error_type=error_type,
            customer_id=customer_id,
            exc_info=True
        )
        
        return {
            'error': {
                'code': error_code,
                'message': message,
                'error_type': error_type,
                'customer_id': customer_id
            },
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def handle_rate_limit_error(self, retry_after: int = 60) -> Dict[str, Any]:
        """Handle rate limit errors."""
        return {
            'error': {
                'code': 'RATE_LIMIT_EXCEEDED',
                'message': 'Rate limit exceeded',
                'retry_after': retry_after
            },
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def create_success_response(self, data: Any, message: str = "Success") -> Dict[str, Any]:
        """Create success response."""
        return {
            'success': True,
            'message': message,
            'data': data,
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def create_error_response(self, error_code: str, message: str, details: Any = None) -> Dict[str, Any]:
        """Create error response."""
        status_code, default_message = self.error_codes.get(error_code, (500, 'Unknown error'))
        
        return {
            'success': False,
            'error': {
                'code': error_code,
                'message': message or default_message,
                'details': details
            },
            'timestamp': datetime.utcnow().isoformat()
        }


class DataSanitizer:
    """Sanitizes input data to prevent injection and other security issues."""
    
    def __init__(self):
        """Initialize data sanitizer."""
        self.config = get_config()
    
    def sanitize_string(self, value: str) -> str:
        """Sanitize string values."""
        if not isinstance(value, str):
            return str(value)
        
        # Remove potential SQL injection patterns
        value = re.sub(r"([';]|/\*|\*/)", '', value)
        
        # Remove HTML tags
        value = re.sub(r'<[^>]+>', '', value)
        
        # Trim whitespace
        value = value.strip()
        
        return value
    
    def sanitize_numeric(self, value: Any) -> Union[int, float]:
        """Sanitize numeric values."""
        if isinstance(value, (int, float)):
            return value
        
        if isinstance(value, str):
            # Remove non-numeric characters except decimal point and minus
            cleaned = re.sub(r'[^\d.-]', '', value)
            
            try:
                if '.' in cleaned:
                    return float(cleaned)
                else:
                    return int(cleaned)
            except ValueError:
                return 0
        
        return 0
    
    def sanitize_record(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize a complete customer record."""
        sanitized = {}
        
        for key, value in data.items():
            if value is None:
                sanitized[key] = None
            elif isinstance(value, str):
                sanitized[key] = self.sanitize_string(value)
            elif isinstance(value, (int, float)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        
        return sanitized
    
    def sanitize_batch(self, data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Sanitize a batch of customer records."""
        return [self.sanitize_record(record) for record in data_list]


# Global instances
validator = DataValidator()
error_handler = ErrorHandler()
sanitizer = DataSanitizer()


def get_validator() -> DataValidator:
    """Get global validator instance."""
    return validator


def get_error_handler() -> ErrorHandler:
    """Get global error handler instance."""
    return error_handler


def get_sanitizer() -> DataSanitizer:
    """Get global sanitizer instance."""
    return sanitizer


if __name__ == "__main__":
    # Test validation
    test_data = {
        'customerID': 'TEST001',
        'gender': 'Male',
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
        'StreamingMovies': 'Yes',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 75.5,
        'TotalCharges': 906.0
    }
    
    # Validate test data
    results = validator.validate_single_record(test_data)
    print("Validation Results:")
    for result in results:
        print(f"  {result.level.value}: {result.message}")
    
    # Test batch validation
    batch_data = [test_data, test_data]
    batch_results = validator.validate_batch(batch_data)
    print(f"\nBatch Validation: {batch_results['summary']}")
