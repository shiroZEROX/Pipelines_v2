"""
Envia trabajos por gRPC sin menu y espera a que terminen. Una linea JSON
por evento (apta para redirigir a resultados/corridas/*.jsonl).

    # un trabajo suelto
    python3 resultados/enviar_trabajos.py uno <etiqueta> <tipo 1|2|3> '<config json>' [semilla]

    # los 34 trabajos de referencia (3 grid search: lineal 8, MLP 18, CNN 8)
    python3 resultados/enviar_trabajos.py referencia <etiqueta> [semilla]

Dentro de Docker:
    docker compose run --rm cliente python3 resultados/enviar_trabajos.py ...
"""
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import grpc

from servidor_cliente import cliente as c
from servidor_cliente.planificador import (
    GRID_REGRESION_LINEAL, GRID_MLP, GRID_CNN, BASE_REFERENCIA
)

ESTADOS_FINALES = ("TERMINADO", "FALLIDO")


def emitir(**campos):
    print(json.dumps(campos), flush=True)


def conectar():
    canal = grpc.insecure_channel(c.SERVIDOR)
    grpc.channel_ready_future(canal).result(timeout=60)
    return c.pb2_grpc.ServicioEntrenamientoStub(canal)


def esperar(stub, nombres_por_job):
    """Consulta cada trabajo hasta que todos terminan o fallan."""

    pendientes = set(nombres_por_job)
    ultimo_progreso = {}

    while pendientes:

        for job_id in sorted(pendientes):

            t = stub.ConsultarTrabajo(
                c.crear_solicitud("ConsultarTrabajo", {"job_id": job_id})
            )

            estado = c.pb2.EstadoTrabajoEnum.Name(t.estado)

            marca = (estado, t.epoca_actual)

            if estado not in ESTADOS_FINALES:

                if ultimo_progreso.get(job_id) != marca:
                    ultimo_progreso[job_id] = marca
                    emitir(progreso=nombres_por_job[job_id], job_id=job_id,
                           estado=estado, epoca=t.epoca_actual,
                           total_epocas=t.total_epocas, nodo=t.nodo_asignado)

                continue

            pendientes.discard(job_id)

            emitir(final=nombres_por_job[job_id], job_id=job_id,
                   estado=estado,
                   metricas=json.loads(t.metricas_json or "{}"),
                   error=t.mensaje_error)

        if pendientes:
            time.sleep(5)


def enviar_uno(argv):

    etiqueta, tipo, config = argv[0], int(argv[1]), json.loads(argv[2])
    semilla = int(argv[3]) if len(argv) > 3 else 42

    stub = conectar()

    r = stub.EnviarEntrenamiento(c.crear_solicitud("EnviarEntrenamiento", {
        "tipo_modelo": tipo,
        "configuracion_json": json.dumps(config),
        "version_datos": etiqueta,
        "semilla": semilla
    }))

    emitir(enviado="uno", job_id=r.job_id, ya_existia=r.ya_existia,
           config=config)

    esperar(stub, {r.job_id: "uno"})


def enviar_referencia(argv):

    etiqueta = argv[0]
    semilla = int(argv[1]) if len(argv) > 1 else 42

    stub = conectar()

    grids = (
        (1, "lineal", GRID_REGRESION_LINEAL, BASE_REFERENCIA["REGRESION_LINEAL"]),
        (2, "mlp", GRID_MLP, BASE_REFERENCIA["MLP"]),
        (3, "cnn", GRID_CNN, BASE_REFERENCIA["CNN"]),
    )

    nombres = {}
    total = 0

    for tipo, nombre, espacio, base in grids:

        r = stub.EnviarGridSearch(c.crear_solicitud("EnviarGridSearch", {
            "tipo_modelo": tipo,
            "espacio_busqueda_json": json.dumps(espacio),
            "configuracion_base_json": json.dumps(base),
            "version_datos": etiqueta,
            "semilla": semilla
        }))

        total += r.total_trabajos

        emitir(lote=nombre, lote_id=r.lote_id, total=r.total_trabajos)

        lote = stub.ConsultarLote(
            c.crear_solicitud("ConsultarLote", {"lote_id": r.lote_id})
        )

        for t in lote.trabajos:
            config = json.loads(t.configuracion_json or "{}")
            nombres[t.job_id] = f"{nombre}:" + json.dumps(
                config, sort_keys=True
            )

    emitir(total_trabajos=total, job_ids_distintos=len(nombres))

    esperar(stub, nombres)


if __name__ == "__main__":

    modo = sys.argv[1]

    if modo == "uno":
        enviar_uno(sys.argv[2:])
    elif modo == "referencia":
        enviar_referencia(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
