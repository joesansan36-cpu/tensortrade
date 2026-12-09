FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    LIVE_TRADING=false \
    DEMO_MODE=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential git wget && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt render-requirements.txt setup.py setup.cfg ./
COPY tensortrade ./tensortrade
COPY README.md ./README.md

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install -r render-requirements.txt && \
    pip install -e .

COPY app.py ./app.py

EXPOSE 10000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
