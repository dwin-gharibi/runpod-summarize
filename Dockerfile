FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
       python3-pip python3-dev build-essential \
       ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

RUN ldconfig /usr/local/cuda-12.1/compat/ || true

RUN python3 -m pip install --no-cache-dir --upgrade pip
RUN python3 -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.3.1+cu121

COPY requirements.txt /requirements.txt
RUN python3 -m pip install --no-cache-dir -r /requirements.txt

RUN python3 -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab', quiet=True)" || true

COPY . .

ENV PYTHONUNBUFFERED=1 \
    SUMMARIZE_MODEL=facebook/bart-large-cnn \
    HF_HOME=/root/.cache/huggingface

CMD ["python3", "-u", "handler.py"]
