FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TSML_MODEL_PATH=/opt/model/model.joblib

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serving]"

ARG MODEL_DIR=artifacts/demo
COPY ${MODEL_DIR}/ /opt/model/

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080
CMD ["uvicorn", "tsml_template.serving.api:app", "--host", "0.0.0.0", "--port", "8080"]
