# Hugging Face Space image: runs the FastAPI service and the Streamlit page together.
# Streamlit is the public page on port 7860; the API listens only inside the container.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs Spaces as user id 1000.
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY requirements-api.txt requirements-demo.txt ./
RUN sed 's/^xgboost==/xgboost-cpu==/' requirements-api.txt > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt -r requirements-demo.txt

COPY --chown=user src/ src/
COPY --chown=user app/ app/
COPY --chown=user demo/ demo/
COPY --chown=user samples/ samples/
COPY --chown=user models/fraud_model.joblib models/fraud_model.joblib
COPY --chown=user start.sh start.sh

USER user
ENV API_URL=http://127.0.0.1:8000
EXPOSE 7860
CMD ["bash", "start.sh"]
