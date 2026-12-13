FROM python:3.11-slim

WORKDIR /app

# Create non-root user (Hugging Face Spaces standard UID 1000)
RUN useradd -m -u 1000 user

COPY requirements.txt /app/requirements.txt

# Install CPU-only PyTorch first to keep image slim & fast to build on HF Spaces
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PORT=7860

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
