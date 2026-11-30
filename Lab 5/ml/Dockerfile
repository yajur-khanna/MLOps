# The ML job: trains the bike-demand model and monitors it, writing JSON-lines logs for Logstash.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Dependencies first, in their own cached layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# A normal user that owns the folders the job writes to
RUN useradd --create-home --uid 1000 mluser \
    && mkdir -p /logs /models /outputs \
    && chown mluser /logs /models /outputs
USER mluser

COPY data/ data/
COPY src/ src/
COPY tests/ tests/

ENV PYTHONPATH=/app/src \
    DATA_PATH=/app/data/hour.csv \
    LOG_DIR=/logs \
    MODEL_DIR=/models \
    OUTPUT_DIR=/outputs

CMD ["python", "src/pipeline.py"]
