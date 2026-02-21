"""
Flask API Server for Customer Churn Prediction

This module provides a RESTful API for real-time customer churn predictions
with comprehensive monitoring, logging, and error handling.

Author: Customer Churn Prediction Project
Date: 2026
"""

from flask import Flask, request, jsonify, g, send_from_directory
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from functools import wraps
import time
import uuid
import json
import os
import io
from typing import Dict, Any, Optional
import redis
import jwt
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Import project modules
from src.config import get_config
from src.logger import get_logger, get_metrics_collector, track_api_request
from src.validation import get_validator, get_error_handler, get_sanitizer
from src.predict import ChurnPredictor

# Initialize Flask app
app = Flask(__name__)

# Load configuration
config = get_config()
app.config['SECRET_KEY'] = config.api.secret_key

# Enable CORS
CORS(app, origins=config.api.cors_origins.split(','))

# Setup rate limiting
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[config.api.rate_limit],
    storage_uri=config.api.rate_limit_storage
)

# Initialize components
logger = get_logger()
metrics_collector = get_metrics_collector()
validator = get_validator()
error_handler = get_error_handler()
sanitizer = get_sanitizer()

# Initialize predictor
predictor = ChurnPredictor(
    model_path=config.model.model_path,
    preprocessor_path=config.model.preprocessor_path,
    threshold=config.model.threshold
)


REQUIRED_UPLOAD_COLUMNS = [
    "CustomerID",
    "Gender",
    "Age",
    "Tenure",
    "PlanType",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "SupportCalls",
    "ContractType",
    "Churn",
]


def _normalize_col(col: str) -> str:
    return ''.join(ch for ch in str(col).strip().lower() if ch.isalnum())


def _align_columns(df: pd.DataFrame) -> (pd.DataFrame, list):
    norm_map = {_normalize_col(c): c for c in df.columns}
    missing = []
    rename_map = {}
    for required in REQUIRED_UPLOAD_COLUMNS:
        key = _normalize_col(required)
        if key in norm_map:
            rename_map[norm_map[key]] = required
        else:
            missing.append(required)
    if missing:
        return df, missing
    return df.rename(columns=rename_map).copy(), []


def _coerce_churn(series: pd.Series) -> pd.Series:
    def map_val(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)):
            if v in [0, 1]:
                return int(v)
            return np.nan
        s = str(v).strip().lower()
        if s in {"yes", "y", "true", "1"}:
            return 1
        if s in {"no", "n", "false", "0"}:
            return 0
        return np.nan

    return series.map(map_val)


def _clean_upload_df(df: pd.DataFrame) -> (pd.DataFrame, dict):
    report = {
        "input_rows": int(df.shape[0]),
        "input_cols": int(df.shape[1]),
        "duplicates_removed": 0,
        "empty_rows_removed": 0,
        "missing_values_fixed": 0,
    }

    before = len(df)
    df2 = df.drop_duplicates().copy()
    report["duplicates_removed"] = int(before - len(df2))

    before = len(df2)
    df2 = df2.dropna(how="all")
    report["empty_rows_removed"] = int(before - len(df2))

    df2["Churn"] = _coerce_churn(df2["Churn"])

    for col in ["Age", "Tenure", "MonthlyCharges", "TotalCharges", "SupportCalls"]:
        df2[col] = pd.to_numeric(df2[col], errors="coerce")

    missing_before = int(df2.isna().sum().sum())
    for col in df2.columns:
        if col == "CustomerID":
            continue
        if pd.api.types.is_numeric_dtype(df2[col]):
            df2[col] = df2[col].fillna(df2[col].median())
        else:
            df2[col] = df2[col].fillna("Unknown")
    missing_after = int(df2.isna().sum().sum())
    report["missing_values_fixed"] = int(max(0, missing_before - missing_after))

    return df2, report


def _kpis_from_df(df: pd.DataFrame, scored: pd.DataFrame) -> dict:
    total = int(len(df))
    churn_rate = float(df["Churn"].mean() * 100.0) if total else 0.0
    revenue_lost = float(df.loc[df["Churn"] == 1, "MonthlyCharges"].sum())
    high_risk = int((scored["churn_probability"] >= 0.8).sum()) if len(scored) else 0
    revenue_at_risk = float(scored.loc[scored["churn_probability"] >= 0.8, "MonthlyCharges"].sum()) if len(scored) else 0.0
    return {
        "totalCustomers": total,
        "churnRate": round(churn_rate, 2),
        "revenueLost": round(revenue_lost, 2),
        "highRiskCustomers": high_risk,
        "revenueAtRisk": round(revenue_at_risk, 2),
    }


def _recommendations(df: pd.DataFrame, scored: pd.DataFrame) -> list:
    recs = []
    short_tenure_pct = float((df["Tenure"] <= 6).mean() * 100.0) if len(df) else 0.0
    if short_tenure_pct >= 25:
        recs.append({
            "title": "Improve onboarding for new customers",
            "impact": "high",
            "content": f"{short_tenure_pct:.1f}% of customers have tenure ≤ 6 months — early-tenure churn risk is elevated.",
            "metrics": "Action: 14-day onboarding journey + success check-ins"
        })

    month_to_month_pct = float(df["ContractType"].astype(str).str.contains("month", case=False, na=False).mean() * 100.0) if len(df) else 0.0
    if month_to_month_pct >= 20:
        recs.append({
            "title": "Convert month-to-month users to annual",
            "impact": "urgent",
            "content": f"{month_to_month_pct:.1f}% are month-to-month; this segment typically churns 2–3× more.",
            "metrics": "Action: Offer 1–2 months free on annual plans"
        })

    high_calls_pct = float((df["SupportCalls"] >= 3).mean() * 100.0) if len(df) else 0.0
    if high_calls_pct >= 10:
        recs.append({
            "title": "Reduce repeat support calls",
            "impact": "high",
            "content": f"{high_calls_pct:.1f}% made 3+ support calls — repeated issues correlate strongly with churn.",
            "metrics": "Action: root-cause fixes + proactive outreach"
        })

    high_risk = scored[scored["churn_probability"] >= 0.8] if len(scored) else pd.DataFrame()
    if len(high_risk) > 0:
        revenue = float(high_risk["MonthlyCharges"].sum())
        recs.append({
            "title": "Call high-risk customers today",
            "impact": "urgent",
            "content": f"{len(high_risk)} customers have churn probability ≥ 80%.",
            "metrics": f"Potential monthly revenue saved: ${revenue:,.0f}"
        })

    return recs[:6]


@app.route('/', methods=['GET'])
def serve_dashboard():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    return send_from_directory(project_root, 'executive_churn_dashboard.html')


@app.route('/api/upload_csv', methods=['POST'])
@limiter.limit("10/minute")
def upload_csv_and_analyze():
    try:
        if 'file' not in request.files:
            return jsonify(error_handler.create_error_response(
                'MISSING_FILE',
                "No file uploaded. Use form-data with key 'file'."
            )), 400

        f = request.files['file']
        if not f.filename.lower().endswith('.csv'):
            return jsonify(error_handler.create_error_response(
                'INVALID_FILE',
                'Please upload a CSV file.'
            )), 400

        # Size check
        f.stream.seek(0, io.SEEK_END)
        size = f.stream.tell()
        f.stream.seek(0)
        if size > config.security.max_request_size:
            return jsonify(error_handler.create_error_response(
                'REQUEST_TOO_LARGE',
                f"File exceeds maximum allowed: {config.security.max_request_size} bytes"
            )), 413

        df_raw = pd.read_csv(f)
        df_aligned, missing = _align_columns(df_raw)
        if missing:
            return jsonify(error_handler.create_error_response(
                'MISSING_COLUMNS',
                'Missing required columns',
                {"missing": missing}
            )), 400

        df_clean, cleaning_report = _clean_upload_df(df_aligned)

        if df_clean['Churn'].isna().any():
            return jsonify(error_handler.create_error_response(
                'INVALID_CHURN_VALUES',
                "Column 'Churn' contains values that could not be interpreted. Use Yes/No or 0/1."
            )), 400

        # Convert to model schema expected by predictor (snake/camel used by existing validator/predictor)
        customers = []
        for _, r in df_clean.iterrows():
            customers.append({
                'customerID': str(r['CustomerID']),
                'gender': str(r['Gender']),
                'age': float(r['Age']) if pd.notna(r['Age']) else None,
                'tenure': float(r['Tenure']) if pd.notna(r['Tenure']) else None,
                'planType': str(r['PlanType']),
                'PaymentMethod': str(r['PaymentMethod']),
                'MonthlyCharges': float(r['MonthlyCharges']) if pd.notna(r['MonthlyCharges']) else None,
                'TotalCharges': float(r['TotalCharges']) if pd.notna(r['TotalCharges']) else None,
                'supportCalls': float(r['SupportCalls']) if pd.notna(r['SupportCalls']) else None,
                'Contract': str(r['ContractType']),
            })

        start_time = time.time()
        prediction_results = predictor.predict_batch(customers)
        duration = time.time() - start_time

        scored = df_clean[[
            'CustomerID', 'Gender', 'Age', 'Tenure', 'PlanType', 'PaymentMethod',
            'MonthlyCharges', 'TotalCharges', 'SupportCalls', 'ContractType', 'Churn'
        ]].copy()

        scored['churn_probability'] = [p['churn_probability'] for p in prediction_results]
        scored['risk_level'] = [p.get('risk_level') for p in prediction_results]

        kpis = _kpis_from_df(df_clean, scored)

        # Aggregations for charts
        churn_by_plan = scored.groupby('PlanType')['Churn'].mean().sort_values(ascending=False)
        churn_by_payment = scored.groupby('PaymentMethod')['Churn'].mean().sort_values(ascending=False)
        churn_by_contract = scored.groupby('ContractType')['Churn'].mean().sort_values(ascending=False)
        churn_by_tenure = scored.copy()
        churn_by_tenure['tenure_bucket'] = pd.cut(
            churn_by_tenure['Tenure'],
            bins=[-np.inf, 3, 6, 12, 24, 48, np.inf],
            labels=['0-3m', '3-6m', '6-12m', '1-2y', '2-4y', '4y+']
        )
        churn_by_tenure = churn_by_tenure.groupby('tenure_bucket', observed=True)['Churn'].mean()

        prob_bins = pd.cut(
            scored['churn_probability'],
            bins=[-np.inf, 0.2, 0.4, 0.6, 0.8, np.inf],
            labels=['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
        ).value_counts().reindex(['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'], fill_value=0)

        top_risk = scored.sort_values('churn_probability', ascending=False).head(20)

        recs = _recommendations(df_clean, scored)

        response = {
            'kpis': kpis,
            'cleaningReport': cleaning_report,
            'charts': {
                'churnByPlan': {
                    'labels': churn_by_plan.index.tolist(),
                    'values': (churn_by_plan.values * 100.0).round(2).tolist(),
                },
                'churnByPaymentMethod': {
                    'labels': churn_by_payment.index.tolist(),
                    'values': (churn_by_payment.values * 100.0).round(2).tolist(),
                },
                'churnByContractType': {
                    'labels': churn_by_contract.index.tolist(),
                    'values': (churn_by_contract.values * 100.0).round(2).tolist(),
                },
                'churnVsTenure': {
                    'labels': [str(x) for x in churn_by_tenure.index.tolist()],
                    'values': (churn_by_tenure.values * 100.0).round(2).tolist(),
                },
                'riskDistribution': {
                    'labels': prob_bins.index.astype(str).tolist(),
                    'values': prob_bins.values.tolist(),
                },
            },
            'topRiskCustomers': top_risk[[
                'CustomerID', 'churn_probability', 'PlanType', 'ContractType', 'PaymentMethod', 'Tenure', 'MonthlyCharges'
            ]].to_dict('records'),
            'recommendations': recs,
            'meta': {
                'rows': int(len(df_clean)),
                'duration_seconds': round(duration, 3),
            }
        }

        return jsonify(error_handler.create_success_response(
            response,
            'CSV processed successfully'
        ))

    except Exception as e:
        logger.error("CSV upload processing failed", exc_info=True)
        return jsonify(error_handler.create_error_response(
            'CSV_PROCESSING_ERROR',
            'Failed to process CSV file'
        )), 500

# Setup Redis for caching if enabled
cache_client = None
if config.cache.enabled:
    try:
        cache_client = redis.Redis(
            host=config.cache.host,
            port=config.cache.port,
            db=config.cache.db,
            password=config.cache.password if config.cache.password else None,
            decode_responses=True
        )
        cache_client.ping()
        logger.info("Redis cache connected successfully")
    except Exception as e:
        logger.error(f"Failed to connect to Redis: {e}")
        cache_client = None


def require_api_key(f):
    """Decorator to require API key authentication."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not config.api.require_api_key:
            return f(*args, **kwargs)
        
        api_key = request.headers.get('X-API-Key')
        if not api_key:
            return jsonify(error_handler.create_error_response(
                'MISSING_API_KEY',
                'API key required'
            )), 401
        
        if api_key not in config.api.api_keys:
            return jsonify(error_handler.create_error_response(
                'INVALID_API_KEY',
                'Invalid API key'
            )), 401
        
        return f(*args, **kwargs)
    return decorated_function


def get_cache_key(prefix: str, identifier: str) -> str:
    """Generate cache key."""
    return f"{prefix}:{identifier}"


def get_from_cache(cache_key: str) -> Optional[Any]:
    """Get value from cache."""
    if not cache_client:
        return None
    
    try:
        cached_value = cache_client.get(cache_key)
        if cached_value:
            return json.loads(cached_value)
    except Exception as e:
        logger.error(f"Cache get error: {e}")
    
    return None


def set_cache(cache_key: str, value: Any, ttl: int = None) -> bool:
    """Set value in cache."""
    if not cache_client:
        return False
    
    try:
        ttl = ttl or config.cache.ttl
        cache_client.setex(cache_key, ttl, json.dumps(value))
        return True
    except Exception as e:
        logger.error(f"Cache set error: {e}")
        return False


@app.before_request
def before_request():
    """Execute before each request."""
    g.request_id = str(uuid.uuid4())
    g.start_time = time.time()
    
    logger.info(
        "Request started",
        request_id=g.request_id,
        method=request.method,
        path=request.path,
        remote_addr=request.remote_addr,
        user_agent=request.headers.get('User-Agent')
    )


@app.after_request
def after_request(response):
    """Execute after each request."""
    duration = time.time() - g.start_time
    
    # Record metrics
    metrics_collector.record_request(
        method=request.method,
        endpoint=request.path,
        status=response.status_code,
        duration=duration
    )
    
    logger.info(
        "Request completed",
        request_id=g.request_id,
        method=request.method,
        path=request.path,
        status=response.status_code,
        duration=duration
    )
    
    # Add custom headers
    response.headers['X-Request-ID'] = g.request_id
    response.headers['X-Response-Time'] = f"{duration:.3f}s"
    
    return response


@app.errorhandler(429)
def ratelimit_handler(e):
    """Handle rate limit exceeded."""
    return jsonify(error_handler.handle_rate_limit_error()), 429


@app.errorhandler(404)
def not_found_handler(e):
    """Handle not found errors."""
    return jsonify(error_handler.create_error_response(
        'NOT_FOUND',
        'Endpoint not found'
    )), 404


@app.errorhandler(500)
def internal_error_handler(e):
    """Handle internal server errors."""
    logger.error(
        "Internal server error",
        request_id=getattr(g, 'request_id', None),
        exc_info=True
    )
    return jsonify(error_handler.create_error_response(
        'INTERNAL_ERROR',
        'Internal server error'
    )), 500


@app.route('/health', methods=['GET'])
@track_api_request('GET', '/health')
def health_check():
    """Health check endpoint."""
    try:
        # Check model availability
        model_loaded = predictor.is_loaded
        
        # Check cache availability
        cache_available = cache_client is not None
        if cache_available:
            try:
                cache_client.ping()
            except:
                cache_available = False
        
        health_status = {
            'status': 'healthy' if model_loaded else 'unhealthy',
            'timestamp': datetime.utcnow().isoformat(),
            'version': config.model.model_version,
            'model_loaded': model_loaded,
            'cache_available': cache_available,
            'environment': config.get_environment()
        }
        
        status_code = 200 if model_loaded else 503
        return jsonify(error_handler.create_success_response(
            health_status,
            "Health check completed"
        )), status_code
        
    except Exception as e:
        logger.error("Health check failed", exc_info=True)
        return jsonify(error_handler.create_error_response(
            'HEALTH_CHECK_FAILED',
            'Health check failed'
        )), 503


@app.route('/metrics', methods=['GET'])
@track_api_request('GET', '/metrics')
def get_metrics():
    """Get application metrics."""
    try:
        metrics_data = metrics_collector.get_summary()
        
        # Add additional metrics
        metrics_data.update({
            'model_info': predictor.get_model_info(),
            'cache_stats': {
                'enabled': config.cache.enabled,
                'connected': cache_client is not None
            },
            'api_info': {
                'version': config.model.model_version,
                'environment': config.get_environment(),
                'rate_limit': config.api.rate_limit
            }
        })
        
        return jsonify(error_handler.create_success_response(
            metrics_data,
            "Metrics retrieved successfully"
        ))
        
    except Exception as e:
        logger.error("Failed to get metrics", exc_info=True)
        return jsonify(error_handler.create_error_response(
            'METRICS_ERROR',
            'Failed to retrieve metrics'
        )), 500


@app.route('/predict', methods=['POST'])
@require_api_key
@limiter.limit("10/minute")
@track_api_request('POST', '/predict')
def predict_single():
    """Predict churn for a single customer."""
    try:
        # Validate request size
        if len(request.data) > config.security.max_request_size:
            return jsonify(error_handler.create_error_response(
                'REQUEST_TOO_LARGE',
                f'Request size exceeds maximum allowed: {config.security.max_request_size} bytes'
            )), 413
        
        # Get and parse data
        data = request.get_json()
        if not data:
            return jsonify(error_handler.create_error_response(
                'INVALID_JSON',
                'Invalid JSON data'
            )), 400
        
        # Sanitize data
        sanitized_data = sanitizer.sanitize_record(data)
        
        # Validate data
        validation_results = validator.validate_single_record(sanitized_data)
        errors = [r for r in validation_results if r.level.value == 'error']
        
        if errors:
            return jsonify(error_handler.handle_validation_error(validation_results)), 400
        
        # Check cache
        customer_id = sanitized_data.get('customerID', 'unknown')
        cache_key = get_cache_key('prediction', customer_id)
        
        cached_result = get_from_cache(cache_key)
        if cached_result:
            logger.info("Prediction served from cache", customer_id=customer_id)
            return jsonify(error_handler.create_success_response(
                cached_result,
                "Prediction retrieved from cache"
            ))
        
        # Make prediction
        start_time = time.time()
        prediction_result = predictor.predict_single(sanitized_data)
        prediction_duration = time.time() - start_time
        
        # Record metrics
        metrics_collector.record_prediction(
            model_version=config.model.model_version,
            result='churn' if prediction_result['churn_prediction'] == 1 else 'no_churn',
            duration=prediction_duration
        )
        
        # Cache result
        set_cache(cache_key, prediction_result, ttl=config.cache.ttl)
        
        logger.info(
            "Prediction completed",
            customer_id=customer_id,
            churn_probability=prediction_result['churn_probability'],
            churn_prediction=prediction_result['churn_prediction'],
            duration=prediction_duration
        )
        
        return jsonify(error_handler.create_success_response(
            prediction_result,
            "Prediction completed successfully"
        ))
        
    except Exception as e:
        customer_id = data.get('customerID') if 'data' in locals() else 'unknown'
        error_response = error_handler.handle_prediction_error(e, customer_id)
        return jsonify(error_response), 500


@app.route('/predict/batch', methods=['POST'])
@require_api_key
@limiter.limit("5/minute")
@track_api_request('POST', '/predict/batch')
def predict_batch():
    """Predict churn for multiple customers."""
    try:
        # Validate request size
        if len(request.data) > config.security.max_request_size:
            return jsonify(error_handler.create_error_response(
                'REQUEST_TOO_LARGE',
                f'Request size exceeds maximum allowed: {config.security.max_request_size} bytes'
            )), 413
        
        # Get and parse data
        data = request.get_json()
        if not data or 'customers' not in data:
            return jsonify(error_handler.create_error_response(
                'INVALID_JSON',
                'Invalid JSON data or missing customers field'
            )), 400
        
        customers = data['customers']
        
        # Validate batch size
        if len(customers) > config.security.max_batch_size:
            return jsonify(error_handler.create_error_response(
                'BATCH_TOO_LARGE',
                f'Batch size exceeds maximum allowed: {config.security.max_batch_size}'
            )), 413
        
        # Sanitize and validate batch
        sanitized_customers = [sanitizer.sanitize_record(customer) for customer in customers]
        validation_results = validator.validate_batch(sanitized_customers)
        
        if not validation_results['is_valid']:
            return jsonify(error_handler.create_error_response(
                'VALIDATION_ERROR',
                'Batch validation failed',
                validation_results
            )), 400
        
        # Process predictions
        start_time = time.time()
        prediction_results = predictor.predict_batch(sanitized_customers)
        prediction_duration = time.time() - start_time
        
        # Record metrics
        churn_count = sum(1 for r in prediction_results if r['churn_prediction'] == 1)
        metrics_collector.record_prediction(
            model_version=config.model.model_version,
            result=f'batch_{len(prediction_results)}',
            duration=prediction_duration
        )
        
        # Prepare response
        response_data = {
            'summary': {
                'total_customers': len(prediction_results),
                'predicted_churn': churn_count,
                'predicted_retain': len(prediction_results) - churn_count,
                'avg_churn_probability': sum(r['churn_probability'] for r in prediction_results) / len(prediction_results)
            },
            'predictions': prediction_results,
            'validation_summary': validation_results['summary']
        }
        
        logger.info(
            "Batch prediction completed",
            total_customers=len(prediction_results),
            predicted_churn=churn_count,
            duration=prediction_duration
        )
        
        return jsonify(error_handler.create_success_response(
            response_data,
            "Batch prediction completed successfully"
        ))
        
    except Exception as e:
        logger.error("Batch prediction failed", exc_info=True)
        return jsonify(error_handler.handle_prediction_error(e)), 500


@app.route('/explain', methods=['POST'])
@require_api_key
@limiter.limit("5/minute")
@track_api_request('POST', '/explain')
def explain_prediction():
    """Get explanation for a prediction."""
    try:
        # Get and parse data
        data = request.get_json()
        if not data:
            return jsonify(error_handler.create_error_response(
                'INVALID_JSON',
                'Invalid JSON data'
            )), 400
        
        # Sanitize and validate data
        sanitized_data = sanitizer.sanitize_record(data)
        validation_results = validator.validate_single_record(sanitized_data)
        errors = [r for r in validation_results if r.level.value == 'error']
        
        if errors:
            return jsonify(error_handler.handle_validation_error(validation_results)), 400
        
        # Get explanation
        explanation = predictor.explain_prediction(sanitized_data)
        
        logger.info(
            "Prediction explanation generated",
            customer_id=sanitized_data.get('customerID', 'unknown')
        )
        
        return jsonify(error_handler.create_success_response(
            explanation,
            "Explanation generated successfully"
        ))
        
    except Exception as e:
        customer_id = data.get('customerID') if 'data' in locals() else 'unknown'
        error_response = error_handler.handle_prediction_error(e, customer_id)
        return jsonify(error_response), 500


@app.route('/model/info', methods=['GET'])
@track_api_request('GET', '/model/info')
def get_model_info():
    """Get model information."""
    try:
        model_info = predictor.get_model_info()
        
        # Add additional information
        model_info.update({
            'api_version': '1.0.0',
            'environment': config.get_environment(),
            'features': {
                'single_prediction': True,
                'batch_prediction': True,
                'prediction_explanation': True,
                'model_interpretability': True
            },
            'limits': {
                'max_batch_size': config.security.max_batch_size,
                'max_request_size': config.security.max_request_size,
                'rate_limit': config.api.rate_limit
            }
        })
        
        return jsonify(error_handler.create_success_response(
            model_info,
            "Model information retrieved successfully"
        ))
        
    except Exception as e:
        logger.error("Failed to get model info", exc_info=True)
        return jsonify(error_handler.create_error_response(
            'MODEL_INFO_ERROR',
            'Failed to retrieve model information'
        )), 500


@app.route('/validate', methods=['POST'])
@require_api_key
@limiter.limit("20/minute")
@track_api_request('POST', '/validate')
def validate_data():
    """Validate customer data without making predictions."""
    try:
        # Get and parse data
        data = request.get_json()
        if not data:
            return jsonify(error_handler.create_error_response(
                'INVALID_JSON',
                'Invalid JSON data'
            )), 400
        
        # Handle single record or batch
        if 'customers' in data:
            # Batch validation
            customers = data['customers']
            sanitized_customers = [sanitizer.sanitize_record(customer) for customer in customers]
            validation_results = validator.validate_batch(sanitized_customers)
            
            response_data = {
                'validation_type': 'batch',
                'results': validation_results
            }
        else:
            # Single record validation
            sanitized_data = sanitizer.sanitize_record(data)
            validation_results = validator.validate_single_record(sanitized_data)
            
            response_data = {
                'validation_type': 'single',
                'results': validation_results
            }
        
        return jsonify(error_handler.create_success_response(
            response_data,
            "Data validation completed"
        ))
        
    except Exception as e:
        logger.error("Data validation failed", exc_info=True)
        return jsonify(error_handler.create_error_response(
            'VALIDATION_ERROR',
            'Data validation failed'
        )), 500


def create_app():
    """Create and configure Flask application."""
    return app


if __name__ == '__main__':
    # Create logs directory if it doesn't exist
    import os
    log_dir = os.path.dirname(config.logging.file_path)
    os.makedirs(log_dir, exist_ok=True)
    
    logger.info(
        "Starting Churn Prediction API",
        host=config.api.host,
        port=config.api.port,
        debug=config.api.debug,
        environment=config.get_environment()
    )
    
    # Start Flask application
    app.run(
        host=config.api.host,
        port=config.api.port,
        debug=config.api.debug,
        threaded=True
    )
