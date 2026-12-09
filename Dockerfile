FROM python:3.11-slim

WORKDIR /app

# Dependencias del sistema mínimas para sentence-transformers/faiss
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# El puerto lo asigna la plataforma de hosting mediante la variable PORT
# (Render, Railway, etc.). Si no existe, usa 7860 (valor que espera HF Spaces).
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
