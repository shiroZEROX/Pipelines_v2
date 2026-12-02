"""
T_base: corre los 34 trabajos de referencia uno tras otro, SIN el
sistema distribuido (sin coordinador, sin gRPC, sin nodos). Es contra
lo que se compara para sacar el % de reduccion.

    docker compose --profile medir run --rm base python3 resultados/correr_base.py <etiqueta> <semilla> <salida.json>

Lo normal es no correrlo a mano, lo corre resultados/medir.py.
"""
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from servidor_cliente.planificador import (
    GRID_REGRESION_LINEAL, GRID_MLP, GRID_CNN, BASE_REFERENCIA,
    generar_combinaciones
)
from servidor_cliente.huella_datos import etiquetar_version
from modelos.regresion_lineal import entrenar_regresion
from modelos.mlp import entrenar_mlp
from modelos.cnn import entrenar_cnn


def main():

    etiqueta = sys.argv[1] if len(sys.argv) > 1 else "v1"
    semilla = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    salida = Path(sys.argv[3] if len(sys.argv) > 3
                  else RAIZ / "resultados" / "medicion" / "base.json")

    # la misma version que usa el coordinador para el job_id
    version_datos = etiquetar_version(etiqueta)

    # mismos trabajos y mismos nombres que resultados/enviar_trabajos.py
    grids = (
        ("lineal", entrenar_regresion, GRID_REGRESION_LINEAL,
         BASE_REFERENCIA["REGRESION_LINEAL"]),
        ("mlp", entrenar_mlp, GRID_MLP, BASE_REFERENCIA["MLP"]),
        ("cnn", entrenar_cnn, GRID_CNN, BASE_REFERENCIA["CNN"]),
    )

    trabajos = {}
    inicio_total = time.time()

    for nombre, funcion, espacio, base in grids:

        for combinacion in generar_combinaciones(espacio):

            configuracion = dict(base)
            configuracion.update(combinacion)

            clave = f"{nombre}:" + json.dumps(configuracion, sort_keys=True)

            inicio = time.time()

            resultado = funcion(
                configuracion=configuracion,
                version_datos=version_datos,
                semilla=semilla
            )

            trabajos[clave] = {
                "segundos": round(time.time() - inicio, 2),
                "metricas": resultado["metricas"]
            }

            print(f"[base] {clave} -> {trabajos[clave]['segundos']} s",
                  flush=True)

    total = round(time.time() - inicio_total, 2)

    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(
        {"tiempo_total": total, "trabajos": trabajos},
        indent=2, default=str
    ), encoding="utf-8")

    print(f"[base] listo: {len(trabajos)} trabajos en {total} s", flush=True)


if __name__ == "__main__":
    main()
