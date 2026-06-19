# =====================================================================
# Stage 1: Dependency Compiler Build Target
# =====================================================================
FROM python:3.10-slim AS builder

WORKDIR /app

# Install system dependencies needed to compile certain python C-extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Cache dependency installations using Docker layer boundaries
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# =====================================================================
# Stage 2: Minimalist Production Image (Secured & Thin)
# =====================================================================
FROM python:3.10-slim AS runner

WORKDIR /app

# Copy compiled python requirements cleanly from builder layer 
COPY --from=builder /root/.local /root/.local
COPY . .

# Force local environment bindings to map execution context cleanly
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONPATH=/app

# Expose port 8000 for FastAPI API access boundaries
EXPOSE 8000

# Run using a production Uvicorn application server instance
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]