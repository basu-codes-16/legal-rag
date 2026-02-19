# ── Build stage ──────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies for packages that compile C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt


# ── Runtime stage ─────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Runtime system libraries needed by PyMuPDF and sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application source
COPY main.py .
COPY src/ ./src/

# Data directory: mount your PDFs here at runtime (read-only)
# chroma_db: mount a host directory here to persist the vector index
VOLUME ["/app/data", "/app/chroma_db"]

# Sentence-transformers caches model weights here; mount to avoid re-download
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface
VOLUME ["/app/.cache"]

# Pass your API key via -e GROQ_API_KEY=... at run time (never bake into image)
ENV GROQ_API_KEY=""
ENV GEMINI_API_KEY=""
ENV OPENROUTER_API_KEY=""

# Default: show help. Override CMD with "ingest" or "query <question>"
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
