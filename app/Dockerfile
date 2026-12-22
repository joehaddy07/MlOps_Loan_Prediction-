
FROM python:3.12-slim

WORKDIR /app

# Application environment configuration
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    BROWSER_GATHER_USAGE_STATS=false

# Install dependencies
COPY app/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy Streamlit application and launcher
COPY app/app.py .
COPY app/launcher.py .

# Copy project source code
COPY src/ ./src/

# Copy trained model artifacts
COPY artifacts/models/ ./artifacts/models/

# Verify that model artifacts can be loaded
RUN python -c "import joblib; joblib.load('artifacts/models/preprocessor.joblib'); joblib.load('artifacts/models/loan_model.joblib'); print('artifacts load ok')"

# Create non-root user
RUN useradd --create-home appuser

USER appuser

# Streamlit and Prometheus metrics ports
EXPOSE 8501 8000

# Start the launcher instead of starting Streamlit directly
CMD ["python", "launcher.py"]
