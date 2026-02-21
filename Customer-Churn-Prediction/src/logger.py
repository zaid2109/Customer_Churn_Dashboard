"""
Logging and Monitoring System for Customer Churn Prediction

This module provides comprehensive logging, monitoring, and alerting capabilities
for the churn prediction application.

Author: Customer Churn Prediction Project
Date: 2026
"""

import logging
import logging.handlers
import json
import time
import psutil
import threading
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
from pathlib import Path
from functools import wraps
from collections import defaultdict, deque
import requests
from prometheus_client import Counter, Histogram, Gauge, start_http_server, CollectorRegistry

from src.config import get_config


class StructuredLogger:
    """Structured logger with JSON formatting and external logging capabilities."""
    
    def __init__(self, name: str = 'churn_prediction'):
        """Initialize the structured logger."""
        self.config = get_config().logging
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, self.config.level.upper()))
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Setup handlers
        self._setup_console_handler()
        self._setup_file_handler()
        self._setup_cloudwatch_handler()
        
        # Metrics
        self.log_counts = defaultdict(int)
        self.error_patterns = defaultdict(int)
    
    def _setup_console_handler(self):
        """Setup console logging handler."""
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        if self.config.json_logs:
            formatter = self._get_json_formatter()
        else:
            formatter = logging.Formatter(self.config.format)
        
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
    
    def _setup_file_handler(self):
        """Setup file logging handler with rotation."""
        log_dir = Path(self.config.file_path).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.handlers.RotatingFileHandler(
            self.config.file_path,
            maxBytes=self.config.max_file_size,
            backupCount=self.config.backup_count
        )
        file_handler.setLevel(getattr(logging, self.config.level.upper()))
        
        if self.config.json_logs:
            formatter = self._get_json_formatter()
        else:
            formatter = logging.Formatter(self.config.format)
        
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
    
    def _setup_cloudwatch_handler(self):
        """Setup AWS CloudWatch logging handler if enabled."""
        if self.config.enable_cloudwatch:
            try:
                import boto3
                from botocore.exceptions import ClientError
                
                cloudwatch_handler = logging.handlers.CloudWatchLogHandler(
                    log_group_name=self.config.cloudwatch_group,
                    stream_name=f"{datetime.now().strftime('%Y-%m-%d')}-app",
                    region_name=self.config.cloudwatch_region
                )
                cloudwatch_handler.setLevel(logging.WARNING)
                
                if self.config.json_logs:
                    formatter = self._get_json_formatter()
                else:
                    formatter = logging.Formatter(self.config.format)
                
                cloudwatch_handler.setFormatter(formatter)
                self.logger.addHandler(cloudwatch_handler)
                
            except ImportError:
                self.logger.warning("boto3 not installed, CloudWatch logging disabled")
            except Exception as e:
                self.logger.error(f"Failed to setup CloudWatch handler: {e}")
    
    def _get_json_formatter(self):
        """Get JSON formatter for structured logging."""
        class JSONFormatter(logging.Formatter):
            def format(self, record):
                log_entry = {
                    'timestamp': datetime.utcnow().isoformat(),
                    'level': record.levelname,
                    'logger': record.name,
                    'message': record.getMessage(),
                    'module': record.module,
                    'function': record.funcName,
                    'line': record.lineno
                }
                
                # Add exception info if present
                if record.exc_info:
                    log_entry['exception'] = self.formatException(record.exc_info)
                
                # Add extra fields
                for key, value in record.__dict__.items():
                    if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 
                                  'pathname', 'filename', 'module', 'lineno', 'funcName', 
                                  'created', 'msecs', 'relativeCreated', 'thread', 
                                  'threadName', 'processName', 'process', 'getMessage', 
                                  'exc_info', 'exc_text', 'stack_info']:
                        log_entry[key] = value
                
                return json.dumps(log_entry)
        
        return JSONFormatter()
    
    def log(self, level: str, message: str, **kwargs):
        """Log a message with additional context."""
        log_method = getattr(self.logger, level.lower())
        extra_data = {k: v for k, v in kwargs.items() if k != 'exc_info'}
        
        if 'exc_info' in kwargs:
            log_method(message, extra=extra_data, exc_info=kwargs['exc_info'])
        else:
            log_method(message, extra=extra_data)
        
        # Track metrics
        self.log_counts[level.upper()] += 1
        
        if level.upper() == 'ERROR':
            # Track error patterns
            error_key = f"{kwargs.get('error_type', 'unknown')}: {message[:50]}"
            self.error_patterns[error_key] += 1
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self.log('INFO', message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.log('WARNING', message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self.log('ERROR', message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self.log('CRITICAL', message, **kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.log('DEBUG', message, **kwargs)


class MetricsCollector:
    """Collects and manages application metrics."""
    
    def __init__(self):
        """Initialize metrics collector."""
        self.config = get_config().monitoring
        self.registry = CollectorRegistry()
        
        # Prometheus metrics
        self.request_count = Counter(
            'http_requests_total',
            'Total HTTP requests',
            ['method', 'endpoint', 'status'],
            registry=self.registry
        )
        
        self.request_duration = Histogram(
            'http_request_duration_seconds',
            'HTTP request duration',
            ['method', 'endpoint'],
            registry=self.registry
        )
        
        self.prediction_count = Counter(
            'predictions_total',
            'Total predictions made',
            ['model_version', 'result'],
            registry=self.registry
        )
        
        self.prediction_duration = Histogram(
            'prediction_duration_seconds',
            'Prediction duration',
            ['model_version'],
            registry=self.registry
        )
        
        self.active_connections = Gauge(
            'active_connections',
            'Number of active connections',
            registry=self.registry
        )
        
        self.memory_usage = Gauge(
            'memory_usage_bytes',
            'Memory usage in bytes',
            registry=self.registry
        )
        
        self.cpu_usage = Gauge(
            'cpu_usage_percent',
            'CPU usage percentage',
            registry=self.registry
        )
        
        self.error_rate = Gauge(
            'error_rate',
            'Error rate percentage',
            registry=self.registry
        )
        
        # Internal metrics
        self.prediction_results = defaultdict(int)
        self.request_times = deque(maxlen=1000)
        self.error_count = 0
        self.total_requests = 0
        
        # Start metrics collection thread
        self._start_collection_thread()
        
        # Start Prometheus server if enabled
        if self.config.prometheus_enabled:
            start_http_server(self.config.prometheus_port, registry=self.registry)
    
    def _start_collection_thread(self):
        """Start background thread for collecting system metrics."""
        def collect_metrics():
            while True:
                try:
                    # System metrics
                    process = psutil.Process()
                    self.memory_usage.set(process.memory_info().rss)
                    self.cpu_usage.set(process.cpu_percent())
                    
                    # Error rate
                    if self.total_requests > 0:
                        self.error_rate.set((self.error_count / self.total_requests) * 100)
                    
                    time.sleep(self.config.health_check_interval)
                    
                except Exception as e:
                    print(f"Error collecting metrics: {e}")
                    time.sleep(60)
        
        thread = threading.Thread(target=collect_metrics, daemon=True)
        thread.start()
    
    def record_request(self, method: str, endpoint: str, status: int, duration: float):
        """Record HTTP request metrics."""
        self.request_count.labels(method=method, endpoint=endpoint, status=status).inc()
        self.request_duration.labels(method=method, endpoint=endpoint).observe(duration)
        
        self.request_times.append(duration)
        self.total_requests += 1
        
        if status >= 400:
            self.error_count += 1
    
    def record_prediction(self, model_version: str, result: str, duration: float):
        """Record prediction metrics."""
        self.prediction_count.labels(model_version=model_version, result=result).inc()
        self.prediction_duration.labels(model_version=model_version).observe(duration)
        self.prediction_results[result] += 1
    
    def get_summary(self) -> Dict[str, Any]:
        """Get metrics summary."""
        avg_response_time = sum(self.request_times) / len(self.request_times) if self.request_times else 0
        
        return {
            'total_requests': self.total_requests,
            'error_count': self.error_count,
            'error_rate': (self.error_count / self.total_requests * 100) if self.total_requests > 0 else 0,
            'avg_response_time': avg_response_time,
            'prediction_results': dict(self.prediction_results),
            'memory_usage_mb': psutil.Process().memory_info().rss / 1024 / 1024,
            'cpu_usage_percent': psutil.Process().cpu_percent()
        }


class AlertManager:
    """Manages alerts based on metrics thresholds."""
    
    def __init__(self, logger: StructuredLogger):
        """Initialize alert manager."""
        self.logger = logger
        self.config = get_config().monitoring
        self.alert_cooldowns = {}
        self.metrics_collector = MetricsCollector()
    
    def check_alerts(self):
        """Check all alert conditions and send alerts if needed."""
        if not self.config.alert_webhook_url:
            return
        
        metrics = self.metrics_collector.get_summary()
        current_time = datetime.now()
        
        # Check error rate
        if metrics['error_rate'] > self.config.alert_thresholds['error_rate']:
            self._send_alert(
                'high_error_rate',
                f"Error rate is {metrics['error_rate']:.2f}%",
                current_time
            )
        
        # Check response time
        if metrics['avg_response_time'] > self.config.alert_thresholds['response_time']:
            self._send_alert(
                'high_response_time',
                f"Average response time is {metrics['avg_response_time']:.2f}s",
                current_time
            )
        
        # Check memory usage
        if metrics['memory_usage_mb'] > (self.config.alert_thresholds['memory_usage'] * 1024):
            self._send_alert(
                'high_memory_usage',
                f"Memory usage is {metrics['memory_usage_mb']:.1f}MB",
                current_time
            )
    
    def _send_alert(self, alert_type: str, message: str, timestamp: datetime):
        """Send alert if not in cooldown period."""
        # Check cooldown
        if alert_type in self.alert_cooldowns:
            time_since_last = timestamp - self.alert_cooldowns[alert_type]
            if time_since_last < timedelta(minutes=15):  # 15 minute cooldown
                return
        
        # Send alert
        try:
            payload = {
                'alert_type': alert_type,
                'message': message,
                'timestamp': timestamp.isoformat(),
                'service': 'churn-prediction',
                'environment': get_config().get_environment()
            }
            
            response = requests.post(
                self.config.alert_webhook_url,
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                self.logger.info(f"Alert sent: {alert_type}", alert_type=alert_type)
                self.alert_cooldowns[alert_type] = timestamp
            else:
                self.logger.error(f"Failed to send alert: {response.status_code}")
        
        except Exception as e:
            self.logger.error(f"Error sending alert: {e}", exc_info=True)


class PerformanceTracker:
    """Tracks performance of functions and API endpoints."""
    
    def __init__(self, logger: StructuredLogger, metrics_collector: MetricsCollector):
        """Initialize performance tracker."""
        self.logger = logger
        self.metrics_collector = metrics_collector
    
    def track_function(self, category: str = 'function'):
        """Decorator to track function performance."""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                function_name = f"{func.__module__}.{func.__name__}"
                
                try:
                    result = func(*args, **kwargs)
                    duration = time.time() - start_time
                    
                    self.logger.debug(
                        f"Function completed: {function_name}",
                        function=function_name,
                        duration=duration,
                        category=category
                    )
                    
                    return result
                
                except Exception as e:
                    duration = time.time() - start_time
                    
                    self.logger.error(
                        f"Function failed: {function_name}",
                        function=function_name,
                        duration=duration,
                        error_type=type(e).__name__,
                        category=category,
                        exc_info=True
                    )
                    
                    raise
            
            return wrapper
        return decorator
    
    def track_api_request(self, method: str, endpoint: str):
        """Decorator to track API request performance."""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                
                try:
                    result = func(*args, **kwargs)
                    status = getattr(result, 'status_code', 200)
                    duration = time.time() - start_time
                    
                    self.metrics_collector.record_request(method, endpoint, status, duration)
                    
                    self.logger.info(
                        f"API request completed: {method} {endpoint}",
                        method=method,
                        endpoint=endpoint,
                        status=status,
                        duration=duration,
                        category='api'
                    )
                    
                    return result
                
                except Exception as e:
                    duration = time.time() - start_time
                    
                    self.metrics_collector.record_request(method, endpoint, 500, duration)
                    
                    self.logger.error(
                        f"API request failed: {method} {endpoint}",
                        method=method,
                        endpoint=endpoint,
                        error_type=type(e).__name__,
                        duration=duration,
                        category='api',
                        exc_info=True
                    )
                    
                    raise
            
            return wrapper
        return decorator


# Global instances
logger = StructuredLogger()
metrics_collector = MetricsCollector()
alert_manager = AlertManager(logger)
performance_tracker = PerformanceTracker(logger, metrics_collector)


def get_logger() -> StructuredLogger:
    """Get global logger instance."""
    return logger


def get_metrics_collector() -> MetricsCollector:
    """Get global metrics collector instance."""
    return metrics_collector


def get_alert_manager() -> AlertManager:
    """Get global alert manager instance."""
    return alert_manager


def get_performance_tracker() -> PerformanceTracker:
    """Get global performance tracker instance."""
    return performance_tracker


# Decorators for easy use
def track_performance(category: str = 'function'):
    """Track function performance."""
    return performance_tracker.track_function(category)


def track_api_request(method: str, endpoint: str):
    """Track API request performance."""
    return performance_tracker.track_api_request(method, endpoint)


if __name__ == "__main__":
    # Test logging and monitoring
    logger.info("Testing logging system", test=True)
    logger.error("Testing error logging", test=True, error_type="TestError")
    
    # Test metrics
    metrics_collector.record_request('GET', '/test', 200, 0.1)
    metrics_collector.record_prediction('1.0.0', 'churn', 0.05)
    
    # Print metrics summary
    print("Metrics Summary:")
    print(json.dumps(metrics_collector.get_summary(), indent=2))
    
    # Test alerts
    alert_manager.check_alerts()
