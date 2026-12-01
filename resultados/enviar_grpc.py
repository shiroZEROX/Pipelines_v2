"""
Envia los trabajos por gRPC sin menu y espera a que terminen.

    docker compose run --rm cliente python3 resultados/enviar_grpc.py <etiqueta>

Imprime una linea JSON por trabajo: job_id, ya_existia, estado, metricas.
"""
import sys, json, time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import grpc
from servidor_cliente import cliente as c

MEJOR_MLP = {"caracteristicas": "geometricas", "tasa_aprendizaje": 0.001,
             "capas_ocultas": [32], "epocas": 100}
TRABAJOS = [
    ("lineal_defecto", 1, {}),
    ("lineal_mejor", 1, {"algoritmo": "ridgecv", "caracteristicas": "geometricas"}),
    ("mlp_defecto", 2, {}),
    ("mlp_mejor", 2, MEJOR_MLP),
    ("cnn_defecto", 3, {}),
]

etiqueta = sys.argv[1]
semilla = 42
canal = grpc.insecure_channel(c.SERVIDOR)
grpc.channel_ready_future(canal).result(timeout=30)
stub = c.pb2_grpc.ServicioEntrenamientoStub(canal)

enviados = []
for nombre, tipo, cfg in TRABAJOS:
    r = stub.EnviarEntrenamiento(c.crear_solicitud("EnviarEntrenamiento", {
        "tipo_modelo": tipo, "configuracion_json": json.dumps(cfg),
        "version_datos": etiqueta, "semilla": semilla}))
    enviados.append((nombre, r.job_id, r.ya_existia))
    print(json.dumps({"enviado": nombre, "job_id": r.job_id, "ya_existia": r.ya_existia}), flush=True)

pendientes = {j for _, j, _ in enviados}
while pendientes:
    for nombre, job_id, ya in enviados:
        if job_id not in pendientes:
            continue
        t = stub.ConsultarTrabajo(c.crear_solicitud("ConsultarTrabajo", {"job_id": job_id}))
        estado = c.pb2.EstadoTrabajoEnum.Name(t.estado)
        if estado in ("TERMINADO", "FALLIDO"):
            pendientes.discard(job_id)
            print(json.dumps({"final": nombre, "job_id": job_id, "estado": estado,
                              "metricas": json.loads(t.metricas_json or "{}"),
                              "error": t.mensaje_error}), flush=True)
    time.sleep(3)
