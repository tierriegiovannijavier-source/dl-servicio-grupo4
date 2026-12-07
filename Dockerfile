# Imagen del servicio de inferencia (solo CPU, sin TensorFlow: usa el intérprete LiteRT)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MAX_MB=5

WORKDIR /servicio

# 1) Dependencias primero, para aprovechar la caché de capas de Docker
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) Código y modelo optimizado (el .keras original no entra en la imagen)
COPY app/ app/
COPY model/modelo_grupo4_q.tflite model/

# 3) Usuario sin privilegios
RUN useradd --create-home servicio && mkdir -p logs && chown -R servicio /servicio
USER servicio

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
