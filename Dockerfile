# Una sola imagen para servidor y trabajadores
FROM ubuntu:24.04

# Argumento al sistema operativo para que el GUI no cause problemas
ARG DEBIAN_FRONTEND=noninteractive

# Se instala Python
RUN apt-get update && \
    apt-get install -y python3 python3-pip && \
    rm -rf /var/lib/apt/lists/*

# Se instalan gRPC y las bibliotecas para los modelos
RUN pip3 install --break-system-packages --no-cache-dir \
    grpcio grpcio-tools \
    numpy==1.26.4 \
    pandas==2.2.3 \
    scikit-learn==1.7.2 \
    matplotlib==3.9.4

# Se instala PyTorch en su versión para CPU
RUN pip3 install --break-system-packages --no-cache-dir \
    torch==2.9.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Para que los print se vean de inmediato en docker logs
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace

# Se copian los archivos del proyecto
COPY servidor_cliente/ ./servidor_cliente/
COPY trabajadores/ ./trabajadores/
COPY modelos/ ./modelos/
COPY comunicacion/ ./comunicacion/
COPY resultados/ver_resultados.py ./resultados/

# Se crean las carpetas para datos y resultados
RUN mkdir -p datos/procesados \
    resultados/modelos \
    resultados/metricas \
    resultados/checkpoints \
    runs

# Se genera el código de Python a partir del .proto
RUN python3 -m grpc_tools.protoc \
    -I./comunicacion \
    --python_out=. \
    --grpc_python_out=. \
    ./comunicacion/entrenamiento.proto

CMD ["sleep", "infinity"]