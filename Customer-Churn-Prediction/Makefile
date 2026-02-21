# Customer Churn Prediction - Makefile
# Provides convenient commands for development, testing, and deployment

.PHONY: help install test lint format clean build run train predict docker-build docker-run deploy

# Default target
help:
	@echo "Customer Churn Prediction - Available Commands:"
	@echo ""
	@echo "Development:"
	@echo "  install     Install Python dependencies"
	@echo "  test        Run all tests"
	@echo "  lint        Run code linting"
	@echo "  format      Format code with black and isort"
	@echo "  clean       Clean temporary files"
	@echo ""
	@echo "Model Operations:"
	@echo "  train       Train the churn prediction model"
	@echo "  predict     Run interactive prediction"
	@echo "  notebook    Start Jupyter notebook"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build Build Docker image"
	@echo "  docker-run   Run Docker container"
	@echo "  docker-stop  Stop Docker container"
	@echo "  docker-clean Clean Docker resources"
	@echo ""
	@echo "Deployment:"
	@echo "  deploy-staging Deploy to staging environment"
	@echo "  deploy-prod   Deploy to production environment"
	@echo "  monitor      Open monitoring dashboard"

# Development commands
install:
	@echo "Installing Python dependencies..."
	pip install -r requirements.txt
	pip install -e .

test:
	@echo "Running tests..."
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

test-unit:
	@echo "Running unit tests..."
	pytest tests/ -v -m "not integration"

test-integration:
	@echo "Running integration tests..."
	pytest tests/ -v -m integration

lint:
	@echo "Running code linting..."
	flake8 src/ tests/
	black --check src/ tests/
	isort --check-only src/ tests/

format:
	@echo "Formatting code..."
	black src/ tests/
	isort src/ tests/

clean:
	@echo "Cleaning temporary files..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/
	rm -rf dist/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .pytest_cache/
	rm -rf logs/*.log

# Model operations
train:
	@echo "Training churn prediction model..."
	python src/train_model.py --data_path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv

predict:
	@echo "Starting interactive prediction..."
	python src/predict.py --mode interactive

notebook:
	@echo "Starting Jupyter notebook..."
	jupyter notebook notebooks/

# Docker commands
docker-build:
	@echo "Building Docker image..."
	docker build -t churn-prediction-api .

docker-run:
	@echo "Running Docker container..."
	docker-compose up -d

docker-stop:
	@echo "Stopping Docker containers..."
	docker-compose down

docker-clean:
	@echo "Cleaning Docker resources..."
	docker-compose down -v
	docker system prune -f

docker-logs:
	@echo "Showing Docker logs..."
	docker-compose logs -f

# Development environment
dev-setup: install
	@echo "Setting up development environment..."
	pre-commit install
	cp .env.example .env
	@echo "Please edit .env file with your configuration"

# Data operations
download-data:
	@echo "Downloading sample data..."
	mkdir -p data/raw
	curl -o data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
		https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

validate-data:
	@echo "Validating data files..."
	python -c "
import pandas as pd
df = pd.read_csv('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')
print(f'Data shape: {df.shape}')
print(f'Missing values: {df.isnull().sum().sum()}')
print('Data validation complete!')
"

# Monitoring and health checks
health:
	@echo "Checking API health..."
	curl -f http://localhost:5000/health || echo "API not running"

monitor:
	@echo "Opening monitoring dashboards..."
	@echo "Grafana: http://localhost:3000 (admin/admin123)"
	@echo "Prometheus: http://localhost:9091"

logs:
	@echo "Showing application logs..."
	tail -f logs/app.log

# Security
security-scan:
	@echo "Running security scan..."
	bandit -r src/ -f json -o security-report.json
	safety check

# Performance
perf-test:
	@echo "Running performance tests..."
	k6 run tests/performance/load-test.js

# Deployment
deploy-staging:
	@echo "Deploying to staging..."
	docker-compose -f docker-compose.staging.yml up -d

deploy-prod:
	@echo "Deploying to production..."
	docker-compose -f docker-compose.prod.yml up -d

# Database operations
db-migrate:
	@echo "Running database migrations..."
	# Add database migration commands here

db-backup:
	@echo "Creating database backup..."
	# Add database backup commands here

# Model management
model-info:
	@echo "Getting model information..."
	python src/predict.py --mode info

model-validate:
	@echo "Validating trained model..."
	python scripts/validate_model.py

model-export:
	@echo "Exporting model artifacts..."
	tar -czf model-artifacts.tar.gz models/ config/

# CI/CD helpers
ci-test:
	@echo "Running CI tests..."
	make lint
	make test
	make security-scan

ci-build:
	@echo "Running CI build..."
	make docker-build
	make docker-run
	sleep 30
	make health
	make docker-stop

# Documentation
docs:
	@echo "Generating documentation..."
	sphinx-build -b html docs/ docs/_build/

docs-serve:
	@echo "Serving documentation..."
	cd docs/_build && python -m http.server 8080

# Utilities
check-deps:
	@echo "Checking for outdated dependencies..."
	pip list --outdated

update-deps:
	@echo "Updating dependencies..."
	pip-review --auto

backup:
	@echo "Creating backup..."
	tar -czf backup-$(shell date +%Y%m%d).tar.gz \
		src/ notebooks/ data/ models/ config/ \
		--exclude='__pycache__' --exclude='*.pyc' --exclude='.git'

restore:
	@echo "Restoring from backup..."
	@echo "Usage: make restore BACKUP=backup-YYYYMMDD.tar.gz"
	tar -xzf $(BACKUP)

# Quick start for new developers
quickstart:
	@echo "Quick start for Customer Churn Prediction..."
	@echo ""
	@echo "1. Installing dependencies..."
	make install
	@echo ""
	@echo "2. Downloading sample data..."
	make download-data
	@echo ""
	@echo "3. Training model..."
	make train
	@echo ""
	@echo "4. Starting API..."
	make docker-run
	@echo ""
	@echo "5. API is ready at http://localhost:5000"
	@echo "   Health check: http://localhost:5000/health"
	@echo "   Monitoring: http://localhost:3000 (admin/admin123)"

# Version management
version:
	@echo "Current version:"
	@grep -r "version" setup.py pyproject.toml 2>/dev/null || echo "Version not found"

bump-patch:
	@echo "Bumping patch version..."
	bump2version patch

bump-minor:
	@echo "Bumping minor version..."
	bump2version minor

bump-major:
	@echo "Bumping major version..."
	bump2version major

# Release management
release:
	@echo "Creating release..."
	make test
	make lint
	make docker-build
	git tag -a v$(shell python setup.py --version) -m "Release v$(shell python setup.py --version)"
	git push origin v$(shell python setup.py --version)

# Quality gates
quality-check:
	@echo "Running quality checks..."
	make lint
	make test
	make security-scan
	@echo "All quality checks passed!"

# Environment management
env-dev:
	@echo "Setting up development environment..."
	cp .env.example .env.dev
	@echo "Please edit .env.dev with your development settings"

env-prod:
	@echo "Setting up production environment..."
	cp .env.example .env.prod
	@echo "Please edit .env.prod with your production settings"

# Advanced utilities
profile:
	@echo "Running profiler..."
	python -m cProfile -o profile.stats src/api.py
	python -c "import pstats; p = pstats.Stats('profile.stats'); p.sort_stats('cumulative').print_stats(20)"

memory-profile:
	@echo "Running memory profiler..."
	python -m memory_profiler src/api.py

# Batch operations
batch-predict:
	@echo "Running batch prediction..."
	python src/predict.py --mode batch --input data/new_customers.csv --output predictions.csv

# Health monitoring
health-check:
	@echo "Comprehensive health check..."
	@echo "API Health:"
	curl -s http://localhost:5000/health | jq . || echo "API not responding"
	@echo ""
	@echo "Docker Status:"
	docker-compose ps
	@echo ""
	@echo "Disk Usage:"
	df -h
	@echo ""
	@echo "Memory Usage:"
	free -h

# Emergency commands
emergency-stop:
	@echo "Emergency stop - stopping all services..."
	docker-compose down
	pkill -f "python src/api.py" || true
	@echo "All services stopped"

emergency-restart:
	@echo "Emergency restart..."
	make emergency-stop
	sleep 5
	make docker-run
	@echo "Services restarted"
