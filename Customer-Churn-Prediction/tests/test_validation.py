"""
Tests for Data Validation Module

This module contains comprehensive tests for the data validation
functionality of the churn prediction application.

Author: Customer Churn Prediction Project
Date: 2026
"""

import pytest
import sys
import os
from unittest.mock import patch, MagicMock

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from validation import DataValidator, ValidationResult, ValidationLevel, ErrorHandler, DataSanitizer


class TestDataValidator:
    """Test cases for DataValidator class."""
    
    @pytest.fixture
    def validator(self):
        """Create validator instance for testing."""
        return DataValidator()
    
    @pytest.fixture
    def valid_customer_data(self):
        """Valid customer data for testing."""
        return {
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
    
    def test_validate_valid_record(self, validator, valid_customer_data):
        """Test validation of a valid customer record."""
        results = validator.validate_single_record(valid_customer_data)
        
        # Should have no error-level results
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        assert len(error_results) == 0, f"Validation errors found: {[r.message for r in error_results]}"
    
    def test_validate_missing_required_fields(self, validator):
        """Test validation with missing required fields."""
        data = {'gender': 'Male'}  # Missing most required fields
        
        results = validator.validate_single_record(data)
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        
        assert len(error_results) > 0
        assert any('Missing required fields' in r.message for r in error_results)
    
    def test_validate_invalid_gender(self, validator, valid_customer_data):
        """Test validation with invalid gender value."""
        valid_customer_data['gender'] = 'Invalid'
        
        results = validator.validate_single_record(valid_customer_data)
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        
        assert len(error_results) > 0
        assert any('gender' in r.field for r in error_results)
    
    def test_validate_invalid_tenure_range(self, validator, valid_customer_data):
        """Test validation with invalid tenure values."""
        # Test negative tenure
        valid_customer_data['tenure'] = -5
        results = validator.validate_single_record(valid_customer_data)
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        
        assert len(error_results) > 0
        assert any('tenure' in r.field for r in error_results)
        
        # Test tenure above maximum
        valid_customer_data['tenure'] = 200
        results = validator.validate_single_record(valid_customer_data)
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        
        assert len(error_results) > 0
        assert any('tenure' in r.field for r in error_results)
    
    def test_validate_invalid_charges(self, validator, valid_customer_data):
        """Test validation with invalid charge values."""
        # Test negative monthly charges
        valid_customer_data['MonthlyCharges'] = -10
        results = validator.validate_single_record(valid_customer_data)
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        
        assert len(error_results) > 0
        assert any('MonthlyCharges' in r.field for r in error_results)
    
    def test_validate_business_logic_phone_service(self, validator, valid_customer_data):
        """Test business logic validation for phone service."""
        # Customer without phone service but with multiple lines
        valid_customer_data['PhoneService'] = 'No'
        valid_customer_data['MultipleLines'] = 'Yes'
        
        results = validator.validate_single_record(valid_customer_data)
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        
        assert len(error_results) > 0
        assert any('phone service' in r.message.lower() for r in error_results)
    
    def test_validate_business_logic_internet_service(self, validator, valid_customer_data):
        """Test business logic validation for internet service."""
        # Customer without internet service but with streaming
        valid_customer_data['InternetService'] = 'No'
        valid_customer_data['StreamingTV'] = 'Yes'
        
        results = validator.validate_single_record(valid_customer_data)
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        
        assert len(error_results) > 0
        assert any('internet service' in r.message.lower() for r in error_results)
    
    def test_validate_case_insensitive_values(self, validator, valid_customer_data):
        """Test case insensitive validation."""
        valid_customer_data['gender'] = 'male'  # Lowercase
        valid_customer_data['Partner'] = 'YES'  # Uppercase
        
        results = validator.validate_single_record(valid_customer_data)
        error_results = [r for r in results if r.level == ValidationLevel.ERROR]
        
        # Should not have errors for case differences
        gender_errors = [r for r in error_results if r.field == 'gender']
        partner_errors = [r for r in error_results if r.field == 'Partner']
        
        assert len(gender_errors) == 0
        assert len(partner_errors) == 0
    
    def test_validate_batch_valid_data(self, validator, valid_customer_data):
        """Test batch validation with valid data."""
        batch_data = [valid_customer_data, valid_customer_data.copy()]
        
        results = validator.validate_batch(batch_data)
        
        assert results['is_valid'] == True
        assert results['summary']['total_records'] == 2
        assert results['summary']['valid_records'] == 2
        assert results['summary']['invalid_records'] == 0
    
    def test_validate_batch_mixed_data(self, validator, valid_customer_data):
        """Test batch validation with mixed valid/invalid data."""
        invalid_data = valid_customer_data.copy()
        invalid_data['gender'] = 'Invalid'
        
        batch_data = [valid_customer_data, invalid_data]
        
        results = validator.validate_batch(batch_data)
        
        assert results['is_valid'] == True  # At least one valid record
        assert results['summary']['total_records'] == 2
        assert results['summary']['valid_records'] == 1
        assert results['summary']['invalid_records'] == 1
    
    def test_validate_batch_too_large(self, validator, valid_customer_data):
        """Test batch validation with too many records."""
        # Create batch larger than allowed
        batch_data = [valid_customer_data.copy() for _ in range(1001)]
        
        results = validator.validate_batch(batch_data)
        
        assert results['is_valid'] == False
        assert 'exceeds maximum' in results['error']
    
    def test_validate_unknown_fields(self, validator, valid_customer_data):
        """Test validation with unknown fields."""
        valid_customer_data['unknown_field'] = 'some_value'
        
        results = validator.validate_single_record(valid_customer_data)
        
        # Should have a warning for unknown field
        warning_results = [r for r in results if r.level == ValidationLevel.WARNING]
        assert any('unknown_field' in r.field for r in warning_results)


class TestErrorHandler:
    """Test cases for ErrorHandler class."""
    
    @pytest.fixture
    def error_handler(self):
        """Create error handler instance for testing."""
        return ErrorHandler()
    
    def test_handle_validation_error(self, error_handler):
        """Test handling of validation errors."""
        validation_results = [
            ValidationResult(
                is_valid=False,
                level=ValidationLevel.ERROR,
                message='Invalid gender',
                field='gender',
                value='invalid',
                suggestion='Use Male or Female'
            )
        ]
        
        response = error_handler.handle_validation_error(validation_results)
        
        assert response['error']['code'] == 'VALIDATION_ERROR'
        assert 'gender' in response['error']['field_errors']
        assert response['error']['field_errors']['gender'][0]['message'] == 'Invalid gender'
    
    def test_handle_prediction_error(self, error_handler):
        """Test handling of prediction errors."""
        error = ValueError('Invalid data format')
        
        response = error_handler.handle_prediction_error(error, 'TEST001')
        
        assert response['error']['code'] == 'DATA_FORMAT_ERROR'
        assert response['error']['customer_id'] == 'TEST001'
        assert response['error']['error_type'] == 'ValueError'
    
    def test_handle_rate_limit_error(self, error_handler):
        """Test handling of rate limit errors."""
        response = error_handler.handle_rate_limit_error(60)
        
        assert response['error']['code'] == 'RATE_LIMIT_EXCEEDED'
        assert response['error']['retry_after'] == 60
    
    def test_create_success_response(self, error_handler):
        """Test creation of success responses."""
        data = {'prediction': 0.85}
        response = error_handler.create_success_response(data, 'Prediction successful')
        
        assert response['success'] == True
        assert response['message'] == 'Prediction successful'
        assert response['data'] == data
        assert 'timestamp' in response
    
    def test_create_error_response(self, error_handler):
        """Test creation of error responses."""
        response = error_handler.create_error_response(
            'INVALID_DATA', 
            'Data is invalid', 
            {'field': 'gender'}
        )
        
        assert response['success'] == False
        assert response['error']['code'] == 'INVALID_DATA'
        assert response['error']['message'] == 'Data is invalid'
        assert response['error']['details'] == {'field': 'gender'}


class TestDataSanitizer:
    """Test cases for DataSanitizer class."""
    
    @pytest.fixture
    def sanitizer(self):
        """Create sanitizer instance for testing."""
        return DataSanitizer()
    
    def test_sanitize_string(self, sanitizer):
        """Test string sanitization."""
        # Test SQL injection prevention
        dirty_string = "Robert'); DROP TABLE users; --"
        clean_string = sanitizer.sanitize_string(dirty_string)
        
        assert "DROP TABLE" not in clean_string
        assert "Robert" in clean_string
        
        # Test HTML tag removal
        html_string = "<script>alert('xss')</script>John"
        clean_string = sanitizer.sanitize_string(html_string)
        
        assert "<script>" not in clean_string
        assert "John" in clean_string
        
        # Test whitespace trimming
        whitespace_string = "  John Doe  "
        clean_string = sanitizer.sanitize_string(whitespace_string)
        
        assert clean_string == "John Doe"
    
    def test_sanitize_numeric(self, sanitizer):
        """Test numeric sanitization."""
        # Test valid numeric string
        numeric_string = "123.45"
        result = sanitizer.sanitize_numeric(numeric_string)
        
        assert result == 123.45
        
        # Test invalid numeric string
        invalid_string = "abc123"
        result = sanitizer.sanitize_numeric(invalid_string)
        
        assert result == 0
        
        # Test integer
        integer_value = 42
        result = sanitizer.sanitize_numeric(integer_value)
        
        assert result == 42
        
        # Test float
        float_value = 3.14
        result = sanitizer.sanitize_numeric(float_value)
        
        assert result == 3.14
    
    def test_sanitize_record(self, sanitizer):
        """Test record sanitization."""
        dirty_record = {
            'customerID': "TEST001'); DROP TABLE users; --",
            'gender': '<script>alert("xss")</script>Male',
            'tenure': '12',
            'MonthlyCharges': 75.5,
            'TotalCharges': '906.00'
        }
        
        clean_record = sanitizer.sanitize_record(dirty_record)
        
        assert "DROP TABLE" not in clean_record['customerID']
        assert "<script>" not in clean_record['gender']
        assert clean_record['tenure'] == '12'
        assert clean_record['MonthlyCharges'] == 75.5
        assert clean_record['TotalCharges'] == '906.00'
    
    def test_sanitize_batch(self, sanitizer):
        """Test batch sanitization."""
        dirty_batch = [
            {
                'customerID': "TEST001'); DROP TABLE users; --",
                'gender': 'Male'
            },
            {
                'customerID': "TEST002<script>alert('xss')</script>",
                'gender': 'Female'
            }
        ]
        
        clean_batch = sanitizer.sanitize_batch(dirty_batch)
        
        assert len(clean_batch) == 2
        assert "DROP TABLE" not in clean_batch[0]['customerID']
        assert "<script>" not in clean_batch[1]['customerID']
        assert clean_batch[0]['gender'] == 'Male'
        assert clean_batch[1]['gender'] == 'Female'


class TestIntegration:
    """Integration tests for validation components."""
    
    def test_validation_pipeline(self):
        """Test complete validation pipeline."""
        validator = DataValidator()
        sanitizer = DataSanitizer()
        error_handler = ErrorHandler()
        
        # Dirty input data
        dirty_data = {
            'customerID': "TEST001'); DROP TABLE users; --",
            'gender': '<script>alert("xss")</script>Male',
            'SeniorCitizen': 0,
            'Partner': 'YES',
            'tenure': '12',
            'PhoneService': 'Yes',
            'MonthlyCharges': '75.5',
            'TotalCharges': '906.0'
        }
        
        # Step 1: Sanitize
        clean_data = sanitizer.sanitize_record(dirty_data)
        
        # Step 2: Validate
        validation_results = validator.validate_single_record(clean_data)
        error_results = [r for r in validation_results if r.level == ValidationLevel.ERROR]
        
        # Step 3: Handle errors if any
        if error_results:
            error_response = error_handler.handle_validation_error(validation_results)
            assert error_response['error']['code'] == 'VALIDATION_ERROR'
        else:
            # Data is valid, proceed with prediction logic
            assert True  # Placeholder for successful validation


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
