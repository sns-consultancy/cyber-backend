# ---------- Base ----------
FROM python:3.11-slim AS base

# System deps (lightweight; good for numpy/scipy/sklearn wheels)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential curl && \
    rm -rf /var/lib/apt/lists/*

# App directory
WORKDIR /app

# Safer default: non-root user
RUN useradd -m appuser
USER appuser

# ---------- Dependencies layer ----------
# Copy only dependency files first to leverage docker layer caching
COPY --chown=appuser:appuser requirements.txt ./requirements.txt

# Install Python deps (no cache to keep image small)
RUN pip install --no-cache-dir -r requirements.txt

# ---------- App layer ----------
# Copy the rest of the app
COPY --chown=appuser:appuser main.py train_model.py ./
# If you already created a model locally, copy it too (optional)
# COPY --chown=appuser:appuser model.joblib ./model.joblib

# Environment
ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    MODEL_PATH=/app/model.joblib

# (Optional) Create the model at build time by uncommenting:
# RUN python train_model.py

# Expose port
EXPOSE 8000

# Healthcheck (simple ping to "/")
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/" || exit 1

# Entry: if model file is missing, train once, then launch API
CMD [ "bash", "-lc", "([ -f ${MODEL_PATH} ] || python train_model.py) && uvicorn main:app --host 0.0.0.0 --port ${PORT}" ]
