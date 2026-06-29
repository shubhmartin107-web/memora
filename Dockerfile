FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml setup.py README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir -e .[server]

EXPOSE 8000

CMD ["uvicorn", "memora.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
