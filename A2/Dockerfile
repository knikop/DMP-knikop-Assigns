# =============================================================================
# Base Build Image Configuration
# =============================================================================
# Use the official Python 3.11 slim variant to minimize final image footprint,
# reduce the security attack surface, and optimize container deployment speeds.
FROM python:3.11-slim

# Configure critical Python operational and runtime variables:
# 1. PYTHONUNBUFFERED: Flushes stdout/stderr buffers immediately; crucial for 
#    real-time streaming to cloud runtime logging systems (e.g., Cloud Run Logs Explorer).
# 2. PYTHONDONTWRITEBYTECODE: Stops Python from compiling source files into .pyc files.
# 3. PIP_NO_CACHE_DIR: Disables the pip download cache to minimize image layer bloat.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Set the primary working directory inside the container context
WORKDIR /app

# =============================================================================
# Layer-Cached Dependency Installation
# =============================================================================
# Copy requirements first to leverage Docker's layer-caching mechanism.
# This prevents rebuilding and reinstalling massive dependencies (like scikit-learn)
# every time minor source code revisions are committed to application files.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install the spaCy NLP language model package pipeline.
# Downloaded explicitly as it is distinct from standard Python wheels found in requirements.txt.
RUN python -m spacy download en_core_web_sm

# =============================================================================
# Model Assets & Internal Application Code
# =============================================================================
# Inject the pre-trained TF-IDF vectorizer and logistic regression binary bundle.
COPY models/ ./models/

# Inject core Python backend processing code modules and application entry point.
COPY preprocessing.py app.py ./

# Inject front-end dashboard static visual and scripting assets.
COPY static/ ./static/

# =============================================================================
# Networking Infrastructure & Permissions Configuration
# =============================================================================
# Expose the network port required for incoming traffic routing.
EXPOSE 8080
ENV PORT=8080

# Security Hardening: Enforce Principle of Least Privilege (PoLP).
# Provision an isolated non-root system user to mitigate standard container-escape vectors.
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# =============================================================================
# Process Orchestration Entrypoint
# =============================================================================
# Execute the production Uvicorn ASGI server process directly via shell 'exec'.
# Using 'exec' ensures the Python runner process adopts PID 1 status, enabling it to
# gracefully catch system SIGTERM events issued during scaling or rolling updates.
CMD exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1