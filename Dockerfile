# Una sola imagen para servidor y trabajadores
FROM ubuntu:24.04

# Argumento al sistema operativo para que el GUI no cause problemas
ARG DEBIAN_FRONTEND=noninteractive

# Reintentos y timeout más largos para conexiones lentas o inestables
ENV PIP_DEFAULT_TIMEOUT=100 \
    PIP_RETRIES=10 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

# Se instala Python
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip && \
    rm -rf /var/lib/apt/lists/*

# Se instala gRPC
RUN pip3 install grpcio==1.76.0 grpcio-tools==1.76.0

# Se instalan las bibliotecas para los modelos (capas separadas)
RUN pip3 install numpy==1.26.4 pandas==2.2.3
RUN pip3 install scikit-learn==1.7.2 joblib==1.5.2 matplotlib==3.9.4

# Se instalan PyTorch y torchvision (CPU) en una sola llamada para que
# pip resuelva versiones compatibles (torch 2.9.1 <-> torchvision 0.24.1)
RUN pip3 install torch==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cpu

WORKDIR /workspace

# Se copian los archivos del proyecto
COPY servidor_cliente/ ./servidor_cliente/
COPY trabajadores/ ./trabajadores/
COPY modelos/ ./modelos/
COPY comunicacion/ ./comunicacion/
COPY dashboard/ ./dashboard/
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