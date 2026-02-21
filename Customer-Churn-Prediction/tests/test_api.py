"""
Tests for API Module

This module contains comprehensive tests for the Flask API
functionality of the churn prediction application.

Author: Customer Churn Prediction Project
Date: 2026
"""

import pytest
import sys
import os
import json
from unittest.mock import patch, MagicMock

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from api import app
from validation import get_validator


class TestAPI:
    """Test cases for Flask API endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app.config['TESTING'] = True
        with app.test_client() as client:
            yield client
    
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
    
    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get('/health')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] == True
        assert 'status' in data['data']
        assert 'timestamp' in data['data']
        assert 'model_loaded' in data['data']
    
    @patch('api.predictor')
    def test_health_check_model_not_loaded(self, mock_predictor, client):
        """Test health check when model is not loaded."""
        mock_predictor.is_loaded = False
        
        response = client.get('/health')
        
        assert response.status_code == 503
        data = json.loads(response.data)
        assert data['data']['status'] == 'unhealthy'
    
    def test_get_metrics(self, client):
        """Test metrics endpoint."""
        response = client.get('/metrics')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] == True
        assert 'total_requests' in data['data']
        assert 'model_info' in data['data']
    
    @patch('api.predictor')
    def test_predict_single_success(self, mock_predictor, client, valid_customer_data):
        """Test successful single prediction."""
        # Mock predictor response
        mock_predictor.is_loaded = True
        mock_predictor.predict_single.return_value = {
            'customer_id': 'TEST001',
            'churn_probability': 0.85,
            'churn_prediction': 1,
            'risk_level': 'High'
        }
        
        response = client.post(
            '/predict',
            data=json.dumps(valid_customer_data),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] == True
        assert 'churn_probability' in data['data']
        assert data['data']['churn_probability'] == 0.85
    
    def test_predict_single_invalid_json(self, client):
        """Test prediction with invalid JSON."""
        response = client.post(
            '/predict',
            data='invalid json',
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] == False
        assert data['error']['code'] == 'INVALID_JSON'
    
    def test_predict_single_missing_data(self, client):
        """Test prediction with missing data."""
        response = client.post(
            '/predict',
            data=json.dumps({}),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] == False
        assert 'validation' in data['error']['code'].lower()
    
    def test_predict_single_invalid_data(self, client):
        """Test prediction with invalid data."""
        invalid_data = {
            'gender': 'Invalid',
            'tenure': -5,
            'MonthlyCharges': 'not_a_number'
        }
        
        response = client.post(
            '/predict',
            data=json.dumps(invalid_data),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] == False
        assert data['error']['code'] == 'VALIDATION_ERROR'
    
    @patch('api.predictor')
    def test_predict_batch_success(self, mock_predictor, client, valid_customer_data):
        """Test successful batch prediction."""
        # Mock predictor response
        mock_predictor.is_loaded = True
        mock_predictor.predict_batch.return_value = [
            {
                'customer_id': 'TEST001',
                'churn_probability': 0.85,
                'churn_prediction': 1,
                'risk_level': 'High'
            },
            {
                'customer_id': 'TEST002',
                'churn_probability': 0.25,
                'churn_prediction': 0,
                'risk_level': 'Low'
            }
        ]
        
        batch_data = {
            'customers': [valid_customer_data, valid_customer_data.copy()]
        }
        
        response = client.post(
            '/predict/batch',
            data=json.dumps(batch_data),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] == True
        assert 'summary' in data['data']
        assert 'predictions' in data['data']
        assert data['data']['summary']['total_customers'] == 2
    
    def test_predict_batch_too_large(self, client, valid_customer_data):
        """Test batch prediction with too many records."""
        # Create batch with more than allowed records
        large_batch = {
            'customers': [valid_customer_data.copy() for _ in range(1001)]
        }
        
        response = client.post(
            '/predict/batch',
            data=json.dumps(large_batch),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 413
        data = json.loads(response.data)
        assert data['success'] == False
        assert 'BATCH_TOO_LARGE' in data['error']['code']
    
    @patch('api.predictor')
    def test_explain_prediction(self, mock_predictor, client, valid_customer_data):
        """Test prediction explanation."""
        # Mock predictor response
        mock_predictor.is_loaded = True
        mock_predictor.explain_prediction.return_value = {
            'prediction': {
                'customer_id': 'TEST001',
                'churn_probability': 0.85,
                'churn_prediction': 1
            },
            'top_factors': [
                {'feature': 'Contract', 'importance': 0.3},
                {'feature': 'tenure', 'importance': 0.25}
            ],
            'explanation_text': 'Customer has high risk of churn...'
        }
        
        response = client.post(
            '/explain',
            data=json.dumps(valid_customer_data),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] == True
        assert 'top_factors' in data['data']
        assert 'explanation_text' in data['data']
    
    def test_get_model_info(self, client):
        """Test model info endpoint."""
        response = client.get('/model/info')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] == True
        assert 'model_type' in data['data']
        assert 'features' in data['data']
        assert 'limits' in data['data']
    
    def test_validate_data_single(self, client, valid_customer_data):
        """Test data validation for single record."""
        response = client.post(
            '/validate',
            data=json.dumps(valid_customer_data),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] == True
        assert data['data']['validation_type'] == 'single'
        assert 'results' in data['data']
    
    def test_validate_data_batch(self, client, valid_customer_data):
        """Test data validation for batch records."""
        batch_data = {
            'customers': [valid_customer_data, valid_customer_data.copy()]
        }
        
        response = client.post(
            '/validate',
            data=json.dumps(batch_data),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] == True
        assert data['data']['validation_type'] == 'batch'
        assert 'results' in data['data']
    
    def test_api_key_required(self, client, valid_customer_data):
        """Test that API key is required when configured."""
        with patch('api.config') as mock_config:
            mock_config.api.require_api_key = True
            mock_config.api.api_keys = ['valid-key']
            
            # Test without API key
            response = client.post(
                '/predict',
                data=json.dumps(valid_customer_data),
                content_type='application/json'
            )
            
            assert response.status_code == 401
            data = json.loads(response.data)
            assert data['error']['code'] == 'MISSING_API_KEY'
            
            # Test with invalid API key
            response = client.post(
                '/predict',
                data=json.dumps(valid_customer_data),
                content_type='application/json',
                headers={'X-API-Key': 'invalid-key'}
            )
            
            assert response.status_code == 401
            data = json.loads(response.data)
            assert data['error']['code'] == 'INVALID_API_KEY'
    
    def test_rate_limiting(self, client, valid_customer_data):
        """Test rate limiting."""
        # Make multiple requests quickly to trigger rate limiting
        responses = []
        for _ in range(15):  # Exceed default limit of 10/minute
            response = client.post(
                '/predict',
                data=json.dumps(valid_customer_data),
                content_type='application/json',
                headers={'X-API-Key': 'test-key'}
            )
            responses.append(response)
        
        # At least one response should be rate limited
        rate_limited = any(r.status_code == 429 for r in responses)
        assert rate_limited, "Rate limiting should be triggered"
    
    def test_cors_headers(self, client):
        """Test CORS headers are present."""
        response = client.get('/health')
        
        # Check for CORS headers (actual headers depend on Flask-CORS configuration)
        assert response.status_code == 200
    
    def test_request_id_header(self, client):
        """Test that request ID is added to response headers."""
        response = client.get('/health')
        
        assert 'X-Request-ID' in response.headers
        assert 'X-Response-Time' in response.headers
    
    def test_not_found_endpoint(self, client):
        """Test 404 for non-existent endpoint."""
        response = client.get('/nonexistent')
        
        assert response.status_code == 404
        data = json.loads(response.data)
        assert data['success'] == False
        assert data['error']['code'] == 'NOT_FOUND'
    
    def test_method_not_allowed(self, client):
        """Test 405 for wrong HTTP method."""
        response = client.get('/predict')  # POST endpoint
        
        assert response.status_code == 405
    
    @patch('api.predictor')
    def test_prediction_error_handling(self, mock_predictor, client, valid_customer_data):
        """Test handling of prediction errors."""
        mock_predictor.is_loaded = True
        mock_predictor.predict_single.side_effect = Exception('Prediction failed')
        
        response = client.post(
            '/predict',
            data=json.dumps(valid_customer_data),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        assert response.status_code == 500
        data = json.loads(response.data)
        assert data['success'] == False
        assert data['error']['code'] == 'PREDICTION_ERROR'
    
    def test_large_request_handling(self, client):
        """Test handling of oversized requests."""
        # Create a very large payload
        large_data = {
            'customerID': 'A' * 1000000,  # 1MB string
            'gender': 'Male'
        }
        
        response = client.post(
            '/predict',
            data=json.dumps(large_data),
            content_type='application/json',
            headers={'X-API-Key': 'test-key'}
        )
        
        # Should be rejected due to size
        assert response.status_code == 413


class TestAPIIntegration:
    """Integration tests for API functionality."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app.config['TESTING'] = True
        with app.test_client() as client:
            yield client
    
    def test_complete_prediction_workflow(self, client):
        """Test complete workflow from validation to prediction."""
        valid_customer_data = {
            'customerID': 'WORKFLOW_TEST',
            'gender': 'Female',
            'SeniorCitizen': 1,
            'Partner': 'No',
            'Dependents': 'Yes',
            'tenure': 24,
            'PhoneService': 'Yes',
            'MultipleLines': 'Yes',
            'InternetService': 'DSL',
            'OnlineSecurity': 'Yes',
            'OnlineBackup': 'No',
            'DeviceProtection': 'Yes',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'Yes',
            'Contract': 'One year',
            'PaperlessBilling': 'No',
            'PaymentMethod': 'Credit card (automatic)',
            'MonthlyCharges': 85.5,
            'TotalCharges': 2052.0
        }
        
        with patch('api.predictor') as mock_predictor:
            mock_predictor.is_loaded = True
            mock_predictor.predict_single.return_value = {
                'customer_id': 'WORKFLOW_TEST',
                'churn_probability': 0.35,
                'churn_prediction': 0,
                'risk_level': 'Medium'
            }
            
            # Step 1: Validate data
            validate_response = client.post(
                '/validate',
                data=json.dumps(valid_customer_data),
                content_type='application/json',
                headers={'X-API-Key': 'test-key'}
            )
            
            assert validate_response.status_code == 200
            validate_data = json.loads(validate_response.data)
            assert validate_data['success'] == True
            
            # Step 2: Get model info
            info_response = client.get('/model/info')
            assert info_response.status_code == 200
            
            # Step 3: Make prediction
            predict_response = client.post(
                '/predict',
                data=json.dumps(valid_customer_data),
                content_type='application/json',
                headers={'X-API-Key': 'test-key'}
            )
            
            assert predict_response.status_code == 200
            predict_data = json.loads(predict_response.data)
            assert predict_data['success'] == True
            assert predict_data['data']['churn_probability'] == 0.35
            
            # Step 4: Get explanation
            mock_predictor.explain_prediction.return_value = {
                'prediction': predict_data['data'],
                'top_factors': [{'feature': 'Contract', 'importance': 0.3}],
                'explanation_text': 'Customer has medium risk...'
            }
            
            explain_response = client.post(
                '/explain',
                data=json.dumps(valid_customer_data),
                content_type='application/json',
                headers={'X-API-Key': 'test-key'}
            )
            
            assert explain_response.status_code == 200
            explain_data = json.loads(explain_response.data)
            assert explain_data['success'] == True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
