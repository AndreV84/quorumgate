FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QUORUMGATE_CONFIG=/etc/quorumgate/quorumgate.toml \
    QUORUMGATE_HOST=0.0.0.0 \
    QUORUMGATE_PORT=8080

COPY pyproject.toml LICENSE README.md ./
COPY quorumgate ./quorumgate
COPY examples/quorumgate.toml /etc/quorumgate/quorumgate.toml

RUN pip install --no-cache-dir . && \
    useradd --create-home --uid 10001 quorumgate

USER quorumgate
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"

ENTRYPOINT ["quorumgate"]
