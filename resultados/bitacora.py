"""
Bitacora de experimentos.

Manda por el sistema distribuido (gRPC) el conjunto de referencia y los
3 experimentos propios, espera a que terminen y escribe
resultados/BITACORA.md con los campos que pide el profe:
ID y job_id, hipotesis, modelo y datos, configuracion, resultados
(validacion, prueba, tiempo y nodo) y conclusion.

Se corre en la misma compu donde estan el coordinador y los trabajadores
(para poder leer el tiempo de entrenamiento de runs/<job_id>/resumen.json):

    docker compose run --rm -v ./runs:/workspace/runs -v ./datos/procesados:/workspace/datos/procesados:ro cliente python3 resultados/bitacora.py v1 42

Si un trabajo ya existia (mismo job_id) no se vuelve a entrenar, solo se
consulta su resultado. Asi se puede correr varias veces sin problema.
"""
import json
import os
import sys
import time
from pathlib import Path

import grpc

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import entrenamiento_pb2 as pb2
import entrenamiento_pb2_grpc as pb2_grpc

from servidor_cliente.planificador import (
    GRID_REGRESION_LINEAL, GRID_MLP, GRID_CNN, BASE_REFERENCIA
)
from servidor_cliente.huella_datos import huella_datos

SERVIDOR = os.environ.get("SERVIDOR_COORDINADOR", "servidor:50051")
SALIDA = RAIZ / "resultados" / "BITACORA.md"

TIPOS = {"REGRESION_LINEAL": 1, "MLP": 2, "CNN": 3}
NOMBRES = {"REGRESION_LINEAL": "Regresion lineal", "MLP": "MLP", "CNN": "CNN"}

# metrica con la que se decide cada experimento: (clave, True si mas grande es mejor)
METRICA = {
    "REGRESION_LINEAL": ("test_rmse", False),
    "MLP": ("test_rmse", False),
    "CNN": ("test_accuracy", True),
}

# columnas que se muestran en las tablas de resultados
COLUMNAS = {
    "REGRESION_LINEAL": ("validation_rmse", "validation_r2", "test_rmse", "test_r2"),
    "MLP": ("validation_rmse", "validation_r2", "test_rmse", "test_r2"),
    "CNN": ("validation_accuracy", "validation_loss", "test_accuracy", "test_loss"),
}

# =========================================================
# EXPERIMENTOS PROPIOS
# cada uno compara una variante base contra una variante nueva
# =========================================================

EXPERIMENTOS = [
    {
        "id": "E1",
        "titulo": "Variables geometricas en la regresion lineal",
        "modelo": "REGRESION_LINEAL",
        "variables": "basicas (tamano, distancia, visibilidad y categoria) contra geometricas "
                     "(se agregan logaritmos, 1/distancia, area y volumen entre distancia al cuadrado)",
        "hipotesis": "Esperamos que con las variables geometricas baje el RMSE de prueba, "
                     "porque los puntos de lidar no dependen de forma lineal del tamano y "
                     "la distancia, y las variables geometricas le dan esa relacion ya hecha "
                     "a un modelo que solo puede sumar.",
        "variantes": [
            ("basicas", {"algoritmo": "ridge", "alpha": 1.0, "caracteristicas": "basicas"}),
            ("geometricas", {"algoritmo": "ridge", "alpha": 1.0, "caracteristicas": "geometricas"}),
        ],
    },
    {
        "id": "E2",
        "titulo": "Efecto de normalizar las variables en el MLP",
        "modelo": "MLP",
        "variables": "variables basicas, con y sin normalizar",
        "hipotesis": "Esperamos que sin normalizar el MLP salga peor (RMSE de prueba mas alto), "
                     "porque las variables estan en escalas muy distintas (distancia en metros "
                     "contra tamanos de menos de 5) y eso hace mas dificil que la red aprenda "
                     "con la misma tasa de aprendizaje.",
        "variantes": [
            ("normalizado", {"capas_ocultas": [64, 32], "tasa_aprendizaje": 0.001,
                             "epocas": 100, "normalizar": True}),
            ("sin normalizar", {"capas_ocultas": [64, 32], "tasa_aprendizaje": 0.001,
                                "epocas": 100, "normalizar": False}),
        ],
    },
    {
        "id": "E3",
        "titulo": "Aumento de datos y normalizacion de imagenes en la CNN",
        "modelo": "CNN",
        "variables": "recortes de imagen de camara frontal clasificados en vehiculo, peaton y otros",
        "hipotesis": "Esperamos que con aumento de datos y normalizacion de imagenes suba la "
                     "accuracy de prueba, porque el dataset mini tiene pocos recortes y el "
                     "aumento le muestra variaciones nuevas, asi memoriza menos. Tambien "
                     "esperamos que tarde mas en entrenar.",
        "variantes": [
            ("sin aumento", {"filtros": 16, "tasa_aprendizaje": 0.001,
                             "tamano_imagen": 64, "epocas": 50}),
            ("con aumento", {"filtros": 16, "tasa_aprendizaje": 0.001,
                             "tamano_imagen": 64, "epocas": 50,
                             "aumento": True, "normalizar_imagenes": True}),
        ],
    },
]


# =========================================================
# COMUNICACION CON EL COORDINADOR
# =========================================================

def conectar():
    canal = grpc.insecure_channel(SERVIDOR)
    grpc.channel_ready_future(canal).result(timeout=60)
    return pb2_grpc.ServicioEntrenamientoStub(canal)


def enviar(stub, modelo, configuracion, version, semilla):
    respuesta = stub.EnviarEntrenamiento(pb2.SolicitudEntrenamiento(
        tipo_modelo=TIPOS[modelo],
        configuracion_json=json.dumps(configuracion),
        version_datos=version,
        semilla=semilla,
    ), timeout=30)
    return respuesta.job_id


def enviar_referencia(stub, version, semilla):
    grids = (("REGRESION_LINEAL", GRID_REGRESION_LINEAL),
             ("MLP", GRID_MLP), ("CNN", GRID_CNN))
    lotes = {}
    for modelo, espacio in grids:
        respuesta = stub.EnviarGridSearch(pb2.SolicitudGridSearch(
            tipo_modelo=TIPOS[modelo],
            espacio_busqueda_json=json.dumps(espacio),
            configuracion_base_json=json.dumps(BASE_REFERENCIA[modelo]),
            version_datos=version,
            semilla=semilla,
        ), timeout=30)
        lotes[modelo] = respuesta.lote_id
        print(f"[referencia] {modelo}: {respuesta.total_trabajos} trabajos", flush=True)
    return lotes


def estado(stub, job_id):
    return stub.ConsultarTrabajo(pb2.ConsultaTrabajo(job_id=job_id), timeout=30)


def esperar(stub, job_ids):
    pendientes = set(job_ids)
    while pendientes:
        for job_id in list(pendientes):
            t = estado(stub, job_id)
            nombre = pb2.EstadoTrabajoEnum.Name(t.estado)
            if nombre in ("TERMINADO", "FALLIDO"):
                pendientes.discard(job_id)
                print(f"[{len(job_ids) - len(pendientes)}/{len(job_ids)}] "
                      f"{nombre} {job_id[:12]} en {t.nodo_asignado}", flush=True)
        if pendientes:
            time.sleep(5)


def datos_trabajo(stub, job_id):
    t = estado(stub, job_id)
    resumen = RAIZ / "runs" / job_id / "resumen.json"
    tiempo = None
    if resumen.exists():
        try:
            tiempo = json.loads(resumen.read_text(encoding="utf-8")).get("tiempo_total_s")
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "job_id": job_id,
        "estado": pb2.EstadoTrabajoEnum.Name(t.estado),
        "nodo": t.nodo_asignado or "-",
        "configuracion": json.loads(t.configuracion_json or "{}"),
        "metricas": json.loads(t.metricas_json or "{}"),
        "error": t.mensaje_error,
        "tiempo": tiempo,
    }


# =========================================================
# ESCRIBIR LA BITACORA
# =========================================================

def num(valor):
    if valor is None:
        return "-"
    try:
        return f"{float(valor):.4f}"
    except (TypeError, ValueError):
        return str(valor)


def seg(valor):
    return "-" if valor is None else f"{float(valor):.1f} s"


def config_corta(configuracion):
    return ", ".join(f"{k}={v}" for k, v in configuracion.items())


def tabla_resultados(modelo, filas, con_variante):
    cols = COLUMNAS[modelo]
    enc = (["Variante"] if con_variante else []) + ["job_id"] + list(cols) + ["Tiempo", "Nodo"]
    lineas = ["| " + " | ".join(enc) + " |", "|" + "---|" * len(enc)]
    for etiqueta, d in filas:
        if d["estado"] != "TERMINADO":
            valores = [f"FALLIDO: {d['error'][:60]}"] + [""] * (len(cols) - 1)
        else:
            valores = [num(d["metricas"].get(c)) for c in cols]
        celdas = ([etiqueta] if con_variante else []) + [f"`{d['job_id'][:12]}`"] + valores \
            + [seg(d["tiempo"]), d["nodo"]]
        lineas.append("| " + " | ".join(celdas) + " |")
    return lineas


def conclusion(exp, resultados):
    clave, mayor_mejor = METRICA[exp["modelo"]]
    (et_a, a), (et_b, b) = resultados
    va, vb = a["metricas"].get(clave), b["metricas"].get(clave)
    if va is None or vb is None:
        return "No se pudo comparar porque algun trabajo no termino. Revisar el error y volver a correr."
    va, vb = float(va), float(vb)
    nueva_mejor = vb > va if mayor_mejor else vb < va
    cambio = vb - va
    texto = (f"Con **{et_b}** el {clave} fue {vb:.4f} contra {va:.4f} con **{et_a}** "
             f"(cambio de {cambio:+.4f}). ")
    if exp["id"] == "E2":
        # aqui la hipotesis es que la variante nueva (sin normalizar) sale peor
        cumplio = not nueva_mejor
    else:
        cumplio = nueva_mejor
    texto += "La hipotesis **se cumplio**." if cumplio else "La hipotesis **no se cumplio**."
    if a["tiempo"] and b["tiempo"]:
        texto += f" Tiempo: {seg(a['tiempo'])} contra {seg(b['tiempo'])}."
    texto += " _(Completar: que aprendimos y por que creemos que salio asi.)_"
    return texto


def escribir(version, semilla, lotes, referencia, experimentos):
    lineas = [
        "# Bitacora de experimentos",
        "",
        f"Todos los trabajos se mandaron por el sistema distribuido (gRPC) con `resultados/bitacora.py`. "
        f"Datos: nuScenes v1.0-mini, version `{version}`, particion por escena "
        f"(entrenamiento, validacion y prueba con escenas distintas), semilla {semilla}.",
        "",
        "## Conjunto de referencia",
        "",
        "34 trabajos: 8 de regresion lineal, 18 de MLP y 8 de CNN. "
        "Es el mismo conjunto que se usa en el reporte de medicion.",
        "",
    ]
    for modelo in ("REGRESION_LINEAL", "MLP", "CNN"):
        lote = lotes.get(modelo)
        lineas += [f"### {NOMBRES[modelo]}", ""]
        filas = [(config_corta(d["configuracion"]), d) for d in referencia[modelo]]
        lineas += tabla_resultados(modelo, filas, True)
        if lote:
            lineas += ["", f"Lote `{lote}`. Mejor configuracion: **{lote_mejor(lote)}**", ""]

    lineas += ["## Experimentos propios", ""]
    for exp, resultados in experimentos:
        ids = ", ".join(f"`{d['job_id'][:12]}`" for _, d in resultados)
        configs = "<br>".join(f"{et}: {config_corta(d['configuracion'])}" for et, d in resultados)
        lineas += [
            f"### {exp['id']}. {exp['titulo']}",
            "",
            "| Campo | Que se escribe |",
            "|---|---|",
            f"| ID | {exp['id']} (job_id: {ids}) |",
            f"| Hipotesis | {exp['hipotesis']} |",
            f"| Modelo y datos | {NOMBRES[exp['modelo']]}, nuScenes v1.0-mini (version `{version}`), "
            f"particion por escena, variables: {exp['variables']} |",
            f"| Configuracion | {configs}<br>semilla {semilla} |",
            f"| Conclusion | {conclusion(exp, resultados)} |",
            "",
            "Resultados:",
            "",
        ]
        lineas += tabla_resultados(exp["modelo"], resultados, True)
        lineas.append("")

    SALIDA.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"\nbitacora escrita en {SALIDA}", flush=True)


_stub = None


def lote_mejor(lote_id):
    r = _stub.ConsultarLote(pb2.ConsultaLote(lote_id=lote_id), timeout=30)
    if not r.mejor_job_id:
        return "-"
    return f"`{r.mejor_job_id[:12]}` ({config_corta(json.loads(r.mejor_configuracion_json))})"


def main():
    global _stub
    etiqueta = sys.argv[1] if len(sys.argv) > 1 else "v1"
    semilla = int(sys.argv[2]) if len(sys.argv) > 2 else 42

    huella = huella_datos()
    version = f"{etiqueta}@{huella}" if huella else etiqueta

    _stub = stub = conectar()
    print(f"conectado a {SERVIDOR}, version de datos {version}", flush=True)

    lotes = enviar_referencia(stub, version, semilla)
    ids_referencia = {}
    for modelo, lote in lotes.items():
        r = stub.ConsultarLote(pb2.ConsultaLote(lote_id=lote), timeout=30)
        ids_referencia[modelo] = [t.job_id for t in r.trabajos]

    ids_experimentos = []
    for exp in EXPERIMENTOS:
        ids = [(et, enviar(stub, exp["modelo"], cfg, version, semilla)) for et, cfg in exp["variantes"]]
        ids_experimentos.append((exp, ids))
        print(f"[{exp['id']}] enviados {len(ids)} trabajos", flush=True)

    todos = [j for ids in ids_referencia.values() for j in ids] + \
            [j for _, ids in ids_experimentos for _, j in ids]
    print(f"esperando {len(set(todos))} trabajos...", flush=True)
    esperar(stub, sorted(set(todos)))

    referencia = {m: [datos_trabajo(stub, j) for j in ids] for m, ids in ids_referencia.items()}
    experimentos = [(exp, [(et, datos_trabajo(stub, j)) for et, j in ids])
                    for exp, ids in ids_experimentos]
    escribir(version, semilla, lotes, referencia, experimentos)


if __name__ == "__main__":
    main()
