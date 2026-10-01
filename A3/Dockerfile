FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so code edits don't reinstall them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && python -m spacy download en_core_web_sm

COPY app ./app
RUN mkdir -p /app/workspace

EXPOSE 8000
# Runs as root on purpose: ./workspace is a bind mount, and a non-root user
# often cannot write to it on Linux hosts.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]