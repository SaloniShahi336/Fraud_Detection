# Fraud Detection API
# Build:  docker build -t fraud-api .
# Run:    docker run --rm -p 8000:8000 fraud-api
# Then open http://localhost:8000/docs

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# XGBoost uses OpenMP for multi-threading.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so Docker can reuse this layer when only code changes.
# xgboost-cpu is the same library without the large GPU add-ons.
COPY requirements-api.txt .
RUN sed 's/^xgboost==/xgboost-cpu==/' requirements-api.txt > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

COPY src/ src/
COPY app/ app/
COPY samples/ samples/
COPY models/fraud_model.joblib models/fraud_model.joblib

# Do not run as root inside the container.
RUN useradd --create-home appuser
USER appuser

# Hosting platforms can set PORT (Hugging Face Spaces uses 7860); default is 8000.
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
