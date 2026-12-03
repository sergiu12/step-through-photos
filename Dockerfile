# Stage 1: Build the React + Vite frontend
FROM node:22-slim AS frontend-builder

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.12 + FFmpeg + ADK + FastAPI runtime for Cloud Run
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.8.13

WORKDIR /app

COPY pyproject.toml README.md LICENSE agents-cli-manifest.yaml ./
COPY step_through_agent/ ./step_through_agent/
COPY backend/ ./backend/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN uv sync --no-dev

EXPOSE 8080

CMD ["sh", "-c", ".venv/bin/uvicorn backend.server:app --host 0.0.0.0 --port ${PORT:-8080} --timeout-keep-alive 300"]
