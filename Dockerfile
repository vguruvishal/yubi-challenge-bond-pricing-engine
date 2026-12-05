# Production image: pinned base tag + pinned requirements, non-root, deterministic env.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pytest.ini .
COPY src ./src
COPY tests ./tests
COPY data ./data
RUN useradd --create-home app && mkdir -p /app/outputs && chown -R app /app
USER app

# Default: price the sample market, write outputs/, run the 20k-bond benchmark.
CMD ["python", "-m", "bondpricer"]
