# VoltFlex UK - Real-Time UK Grid Balancing, EV/Battery Dispatch & Flexibility Copilot
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY docs/ ./docs/

RUN pip install --upgrade pip && \
    pip install -e .

RUN mkdir -p data/raw data/processed data/quarantine mlruns

# run without root
RUN useradd --uid 10001 --create-home app && chown -R app /app
USER 10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
