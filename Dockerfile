FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch first to avoid ~3GB of unused CUDA wheels on CPU Spaces
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY data ./data
COPY app.py ./app.py
COPY .streamlit ./.streamlit

RUN pip install --no-cache-dir -e . && chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    HF_HOME=/home/user/.cache/huggingface

# Pre-cache default open-vocab NER, fine-tuned Bi-Encoder v2, and distilled CPU Cross-Encoder
RUN python -c "from gliner import GLiNER; from sentence_transformers import SentenceTransformer, CrossEncoder; GLiNER.from_pretrained('urchade/gliner_small-v2.1'); SentenceTransformer('ash-myth/resumeiq-bge-small-v2'); CrossEncoder('ash-myth/resumeiq-minilm-reranker-v1')"

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
