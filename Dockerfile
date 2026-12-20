# Stage 1: Build React + TypeScript + Vite frontend into static dist/
FROM node:22-alpine AS frontend-builder

WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: build the C++17 aeronav_core extension into a wheel. Compilers, CMake and the
# pybind11 headers live only in this stage; the runtime image just installs the finished wheel.
FROM python:3.12-slim AS core-builder

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY cpp/ ./cpp/
RUN pip wheel --no-deps --wheel-dir /wheels ./cpp

# Stage 3: Slim Python 3.12 runtime (NO PyTorch, NO Ultralytics, NO compilers)
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENCV_NUM_THREADS=1 \
    MAVLINK20=1 \
    AERONAV_FRONTEND_DIST=/app/frontend/dist

# Minimal shared libs needed by opencv-python-headless on Debian slim (no X11/Mesa bloat).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Pre-built C++ planner core. Falls back to the pure-Python planner if it ever fails to import.
COPY --from=core-builder /wheels /tmp/wheels
RUN pip install --no-cache-dir --no-deps /tmp/wheels/*.whl && rm -rf /tmp/wheels

COPY backend/app ./app
COPY backend/assets ./assets
COPY backend/models ./models
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

RUN useradd --create-home --shell /usr/sbin/nologin aeronav && \
    chown -R aeronav:aeronav /app
USER aeronav

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
