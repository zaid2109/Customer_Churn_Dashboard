#!/bin/bash
# Docker Entrypoint Script for Customer Churn Prediction API

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if required files exist
check_required_files() {
    print_info "Checking required files..."
    
    local missing_files=()
    
    # Check model file
    if [[ ! -f "$MODEL_PATH" ]]; then
        missing_files+=("$MODEL_PATH")
    fi
    
    # Check preprocessor file
    if [[ ! -f "$PREPROCESSOR_PATH" ]]; then
        missing_files+=("$PREPROCESSOR_PATH")
    fi
    
    # Check data directory
    if [[ ! -d "/app/data" ]]; then
        print_warn "Data directory not found, creating..."
        mkdir -p /app/data
    fi
    
    # Check logs directory
    if [[ ! -d "/app/logs" ]]; then
        print_warn "Logs directory not found, creating..."
        mkdir -p /app/logs
    fi
    
    # Report missing files
    if [[ ${#missing_files[@]} -gt 0 ]]; then
        print_error "Missing required files:"
        for file in "${missing_files[@]}"; do
            echo "  - $file"
        done
        print_error "Please mount the required files or run the training script first."
        exit 1
    fi
    
    print_info "All required files found."
}

# Function to validate environment variables
validate_environment() {
    print_info "Validating environment variables..."
    
    # Set defaults if not provided
    export ENVIRONMENT=${ENVIRONMENT:-"production"}
    export API_HOST=${API_HOST:-"0.0.0.0"}
    export API_PORT=${API_PORT:-"5000"}
    export LOG_LEVEL=${LOG_LEVEL:-"INFO"}
    export LOG_FILE_PATH=${LOG_FILE_PATH:-"/app/logs/app.log"}
    export MODEL_PATH=${MODEL_PATH:-"/app/models/churn_model.pkl"}
    export PREPROCESSOR_PATH=${PREPROCESSOR_PATH:-"/app/models/preprocessor.pkl"}
    export PREDICTION_THRESHOLD=${PREDICTION_THRESHOLD:-"0.5"}
    
    # Validate critical environment variables
    if [[ -z "$MODEL_PATH" ]]; then
        print_error "MODEL_PATH environment variable is required"
        exit 1
    fi
    
    if [[ -z "$PREPROCESSOR_PATH" ]]; then
        print_error "PREPROCESSOR_PATH environment variable is required"
        exit 1
    fi
    
    print_info "Environment variables validated."
}

# Function to initialize database (if needed)
initialize_database() {
    if [[ -n "$DB_HOST" ]]; then
        print_info "Initializing database connection..."
        # Add database initialization logic here if needed
        print_info "Database connection configured."
    fi
}

# Function to start monitoring services
start_monitoring() {
    print_info "Starting monitoring services..."
    
    # Start Prometheus metrics server (if enabled)
    if [[ "$PROMETHEUS_ENABLED" == "True" ]]; then
        print_info "Prometheus metrics enabled on port ${PROMETHEUS_PORT:-9090}"
    fi
    
    # Start health check endpoint
    print_info "Health check endpoint configured on port ${API_PORT:-5000}"
}

# Function to run application health check
run_health_check() {
    print_info "Running application health check..."
    
    # Wait for application to start
    sleep 5
    
    # Check if application is responding
    if curl -f http://localhost:${API_PORT:-5000}/health > /dev/null 2>&1; then
        print_info "Application health check passed."
    else
        print_error "Application health check failed."
        exit 1
    fi
}

# Function to handle graceful shutdown
graceful_shutdown() {
    print_info "Received shutdown signal, gracefully shutting down..."
    
    # Send SIGTERM to the main process
    if [[ -n "$PID" ]]; then
        kill -TERM "$PID"
        wait "$PID"
    fi
    
    print_info "Application shutdown complete."
    exit 0
}

# Set up signal handlers
trap graceful_shutdown SIGTERM SIGINT

# Main execution
main() {
    print_info "Starting Customer Churn Prediction API..."
    print_info "Environment: $ENVIRONMENT"
    print_info "Version: $(cat /app/VERSION.txt 2>/dev/null || echo 'unknown')"
    
    # Validate environment
    validate_environment
    
    # Check required files
    check_required_files
    
    # Initialize services
    initialize_database
    start_monitoring
    
    # Create version file if it doesn't exist
    if [[ ! -f "/app/VERSION.txt" ]]; then
        echo "1.0.0" > /app/VERSION.txt
    fi
    
    # Print configuration summary
    print_info "Configuration Summary:"
    echo "  - API Host: $API_HOST"
    echo "  - API Port: $API_PORT"
    echo "  - Log Level: $LOG_LEVEL"
    echo "  - Model Path: $MODEL_PATH"
    echo "  - Preprocessor Path: $PREPROCESSOR_PATH"
    echo "  - Prediction Threshold: $PREDICTION_THRESHOLD"
    
    # Start the application in background
    print_info "Starting application..."
    exec "$@" &
    PID=$!
    
    # Run health check in background
    (run_health_check) &
    
    # Wait for the application
    wait "$PID"
}

# Execute main function
main "$@"
