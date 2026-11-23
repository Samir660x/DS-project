FROM python:3.12-slim

WORKDIR /app

# Install system utilities and build tools
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ curl && \
    rm -rf /var/lib/apt/lists/*

# Set up dedicated Python virtual environment
RUN python -m venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"
ENV VIRTUAL_ENV="/app/.venv"
ENV HF_HOME="/root/.cache/huggingface"

# Install project dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Download model weights into local Hugging Face cache at build time
ARG HF_TOKEN=""
ENV HF_TOKEN=${HF_TOKEN}
RUN python -c "import os; from huggingface_hub import snapshot_download; token = os.environ.get('HF_TOKEN') or None; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', token=token)"

# Copy application source code
COPY . .

ENTRYPOINT ["python", "main.py"]

