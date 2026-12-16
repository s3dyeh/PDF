FROM python:3.13-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY realsoft_pdf-*.whl ./
RUN set -eu; set -- realsoft_pdf-*.whl; test "$#" = 1; \
    python -m pip install --no-cache-dir --only-binary=:all: "./$1[server]"; \
    python -m pip check
COPY config.json gateway.py ./
COPY models/ ./models/
COPY tessdata/ ./tessdata/
RUN python -m realsoft_pdf doctor --config config.json
USER 10001:10001
CMD ["python", "-m", "uvicorn", "gateway:application", "--factory", "--host", "0.0.0.0", "--port", "8765", "--no-access-log", "--no-proxy-headers"]
