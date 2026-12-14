FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# Dependencies first, for Docker layer caching.
# Pin scikit-learn, pandas, numpy and joblib to the SAME versions used for training.
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The app, the project package the saved model needs to unpickle, and the trained files.
COPY app/app.py .
COPY src/ ./src/
COPY artifacts/models/ ./artifacts/models/

# Fail the BUILD (not the running pod) if the saved files cannot be loaded here.
RUN python -c "import joblib; joblib.load('artifacts/models/preprocessor.joblib'); joblib.load('artifacts/models/loan_model.joblib'); print('artifacts load ok')"

RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]