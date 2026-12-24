FROM python:3.12-slim

ARG BUILD_SHA=dev
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8766 \
    WORKSPACE=/workspace \
    OLLAMA_URL=http://host.docker.internal:11434 \
    MODEL=qwen2.5-coder:3b \
    BUILD_SHA=${BUILD_SHA}

WORKDIR /app
COPY app.py /app/app.py

RUN useradd --uid 10001 --create-home intern \
    && mkdir -p /workspace \
    && chown -R intern:intern /app /workspace
USER intern

EXPOSE 8766
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8766/health', timeout=4)"

CMD ["python3", "/app/app.py"]
