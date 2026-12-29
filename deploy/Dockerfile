ARG PY_VERSION=3.12
FROM python:${PY_VERSION}-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py index.html model.keras ./
ARG APP_VERSION=dev
ENV APP_VERSION=$APP_VERSION
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
