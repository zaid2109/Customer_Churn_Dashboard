# Customer Churn Prediction API - Dockerfile
# Multi-stage build for optimized production deployment

# Stage 1: Build stage
FROM python:3.9-slim as builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    make \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Create and activate virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Stage 2: Production stage
FROM python:3.9-slim as production

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# Install runtime system dependencies
RUN apt-get update && apt-get install -y \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user
RUN groupadd -r churnuser && useradd -r -g churnuser churnuser

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv

# Create application directories
RUN mkdir -p /app/logs /app/data /app/models && \
    chown -R churnuser:churnuser /app

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=churnuser:churnuser src/ ./src/
COPY --chown=churnuser:churnuser data/ ./data/
COPY --chown=churnuser:churnuser models/ ./models/

# Copy entrypoint script
COPY --chown=churnuser:churnuser docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# Switch to non-root user
USER churnuser

# Expose ports
EXPOSE 5000 8000 9090

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

# Set default environment variables
ENV ENVIRONMENT=production \
    API_HOST=0.0.0.0 \
    API_PORT=5000 \
    LOG_LEVEL=INFO \
    LOG_FILE_PATH=/app/logs/app.log \
    MODEL_PATH=/app/models/churn_model.pkl \
    PREPROCESSOR_PATH=/app/models/preprocessor.pkl

# Volume mounts
VOLUME ["/app/logs", "/app/data", "/app/models"]

# Entrypoint
ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["python", "src/api.py"]
