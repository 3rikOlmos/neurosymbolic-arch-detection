# Imagen base ligera de Python
FROM python:3.11-slim

# Evitar archivos .pyc y habilitar salida inmediata en logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# Instalar dependencias del sistema mínimas
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias de Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copiar código, modelo entrenado e imágenes de prueba
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/

# Crear carpeta de salida
RUN mkdir -p /app/output

# Punto de entrada: ejecuta el pipeline de inferencia
ENTRYPOINT ["python", "src/inference.py"]

# Comando por defecto: inferencia por lote sobre las imágenes de muestra
CMD ["--batch", "data/sample"]
