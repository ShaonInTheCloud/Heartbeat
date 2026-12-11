FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    GIT_PYTHON_REFRESH=quiet

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && groupadd --gid 10001 heartbeat \
    && useradd --uid 10001 --gid heartbeat --create-home heartbeat \
    && install -d -o heartbeat -g heartbeat /data /app/runs /tmp/matplotlib

COPY heartbeat/ ./heartbeat/
COPY run_demo.py .

USER heartbeat:heartbeat
CMD ["python", "run_demo.py"]
