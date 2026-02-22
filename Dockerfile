# -----------------------------------------------------------
# SageMaker-compatible container for LightOnOCR-2-1B (GPU)
# -----------------------------------------------------------
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_LAUNCH_BLOCKING=1
# Fix HF model cache to a known path so build-time download = runtime path
ENV HF_HOME=/opt/ml/model_cache
ENV TRANSFORMERS_CACHE=/opt/ml/model_cache

# ---- System deps ----
RUN apt-get update && apt-get install -y --no-install-recommends \
  python3.11 python3.11-venv python3-pip curl && \
  ln -sf /usr/bin/python3.11 /usr/bin/python && \
  ln -sf /usr/bin/python3.11 /usr/bin/python3 && \
  rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ml/code

# ---- Python deps ----
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
  pip install --no-cache-dir \
  torch --index-url https://download.pytorch.org/whl/cu121 && \
  pip install --no-cache-dir -r requirements.txt

# ---- Download model weights at build time ----
RUN python -c "from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor; LightOnOcrProcessor.from_pretrained('lightonai/LightOnOCR-2-1B'); LightOnOcrForConditionalGeneration.from_pretrained('lightonai/LightOnOCR-2-1B')"

# ---- Copy inference code ----
COPY serve.py .

# SageMaker expects port 8080
EXPOSE 8080

# gunicorn: 1 worker (GPU is not thread-safe), 600s timeout for slow OCR jobs
ENTRYPOINT ["gunicorn", "--workers", "1", "--timeout", "600", "--bind", "0.0.0.0:8080", "serve:app"]
