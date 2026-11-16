# A small Python base: the slim image leaves out compilers and docs the training job never uses.
FROM python:3.12-slim

# Print logs straight away, and do not write .pyc files into the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependencies first, in their own layer: editing the code later reuses this cached layer instead of reinstalling.
COPY src/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run as a normal user, not as root.
RUN useradd --create-home --uid 1000 trainer \
    && mkdir -p /app/outputs \
    && chown trainer /app/outputs
USER trainer

COPY src/ .
COPY data/ data/

# Defaults for train.py. Change any of them at run time: docker run -e N_ESTIMATORS=400 ...
ENV DATA_PATH=/app/data/abalone.csv \
    OUTPUT_DIR=/app/outputs \
    N_ESTIMATORS=200 \
    MIN_SAMPLES_LEAF=5 \
    TEST_SIZE=0.2 \
    RANDOM_STATE=42

# The default command trains. Run "python predict.py" in the same image to use the saved model.
CMD ["python", "train.py"]
