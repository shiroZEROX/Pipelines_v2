"""
Compara los entrenamientos guardados en runs/.

Uso (desde la raíz del proyecto):
    python3 resultados/ver_resultados.py
    python3 resultados/ver_resultados.py --runs runs --salida resultados/comparativa

Genera:
    por_job.csv, por_modelo.csv, comparativa.md, curvas_combinadas.png
"""

import argparse
import csv
import io
import json
import os
import tempfile

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

COLUMNAS_BASE = [
    "modelo",
    "job_id",
    "estado",
    "worker_id",
    "semilla",
    "version_datos",
    "inicio",
    "fin",
    "tiempo_total_s",
    "epocas_registradas",
    "historial_completo",
    "hiperparametros"
]

METRICAS = [
    "validation_mae",
    "validation_rmse",
    "validation_r2",
    "validation_loss",
    "validation_accuracy",
    "test_mae",
    "test_rmse",
    "test_r2",
    "test_loss",
    "test_accuracy"
]

# Métrica de validación con la que se elige el mejor trabajo de cada modelo.
CRITERIOS = {
    "REGRESION_LINEAL": ("validation_rmse", min),
    "MLP": ("validation_rmse", min),
    "CNN": ("validation_accuracy", max)
}


def escribir_atomico(ruta, escribir):

    ruta.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporal = tempfile.mkstemp(
        prefix=".tmp_",
        suffix=ruta.suffix,
        dir=ruta.parent
    )

    os.close(descriptor)

    try:
        escribir(temporal)
        os.chmod(temporal, 0o644)
        os.replace(temporal, ruta)

    finally:
        if os.path.exists(temporal):
            os.remove(temporal)


def leer_trabajos(ruta_runs):
    """
    Devuelve (trabajos, avisos). Un directorio ilegible no detiene el resto.
    """

    trabajos = []
    avisos = []

    for directorio in sorted(ruta_runs.glob("*")):

        if not directorio.is_dir():
            continue

        ruta = directorio / "resumen.json"

        if not ruta.exists():
            ruta = directorio / "fallo.json"

        if not ruta.exists():
            avisos.append(
                f"{directorio.name}: sin resumen.json ni fallo.json "
                "(en ejecución o interrumpido)."
            )
            continue

        try:
            datos = json.loads(ruta.read_text(encoding="utf-8"))
            datos["job_id"], datos["modelo"], datos["estado"]

        except (OSError, ValueError, KeyError, TypeError) as error:
            avisos.append(f"{directorio.name}: {ruta.name} ilegible ({error}).")
            continue

        datos["_historial"] = []
        ruta_historial = directorio / "historial.csv"

        if ruta_historial.exists():
            with open(ruta_historial, encoding="utf-8", newline="") as archivo:
                datos["_historial"] = list(csv.DictReader(archivo))

        trabajos.append(datos)

    trabajos.sort(key=lambda t: (t["modelo"], t.get("inicio", "")))

    return trabajos, avisos


def fila_trabajo(trabajo):

    fila = {columna: trabajo.get(columna) for columna in COLUMNAS_BASE}

    if trabajo.get("hiperparametros") is not None:
        fila["hiperparametros"] = json.dumps(
            trabajo["hiperparametros"],
            sort_keys=True,
            ensure_ascii=False
        )

    metricas = trabajo.get("metricas_finales", {})

    for nombre in METRICAS:
        fila[nombre] = metricas.get(nombre)

    fila["mensaje_error"] = trabajo.get("mensaje_error")

    return fila


def filas_por_modelo(filas):

    resumen = []

    for modelo in sorted({fila["modelo"] for fila in filas}):

        grupo = [f for f in filas if f["modelo"] == modelo]
        terminados = [f for f in grupo if f["estado"] == "TERMINADO"]
        criterio, elegir = CRITERIOS[modelo]

        candidatos = [f for f in terminados if f[criterio] is not None]

        mejor = (
            elegir(candidatos, key=lambda f: f[criterio])
            if candidatos else {}
        )

        tiempos = [f["tiempo_total_s"] for f in terminados]

        fila = {
            "modelo": modelo,
            "trabajos": len(grupo),
            "terminados": len(terminados),
            "fallidos": len(grupo) - len(terminados),
            "tiempo_medio_s": (
                sum(tiempos) / len(tiempos) if tiempos else None
            ),
            "criterio": criterio,
            "mejor_job_id": mejor.get("job_id"),
            "mejor_hiperparametros": mejor.get("hiperparametros")
        }

        for nombre in METRICAS:
            fila[nombre] = mejor.get(nombre)

        resumen.append(fila)

    return resumen


def sin_columnas_vacias(filas):

    columnas = [
        c for c in filas[0]
        if any(f[c] is not None for f in filas)
    ]

    return columnas, [{c: f[c] for c in columnas} for f in filas]


def texto_csv(filas):

    columnas, filas = sin_columnas_vacias(filas)
    salida = io.StringIO()
    escritor = csv.DictWriter(salida, fieldnames=columnas, lineterminator="\n")
    escritor.writeheader()
    escritor.writerows(filas)

    return salida.getvalue()


def celda(valor):

    if valor is None:
        return ""

    if isinstance(valor, float):
        return f"{valor:.4f}"

    return str(valor).replace("|", "\\|").replace("\n", " ")


def tabla_markdown(filas):

    columnas, filas = sin_columnas_vacias(filas)

    lineas = [
        "| " + " | ".join(columnas) + " |",
        "|" + "---|" * len(columnas)
    ]

    lineas += [
        "| " + " | ".join(celda(f[c]) for c in columnas) + " |"
        for f in filas
    ]

    return "\n".join(lineas)


def figura_curvas(trabajos, destino):
    """
    Un panel por modelo: las pérdidas (MSE o entropía cruzada) no son
    comparables entre regresión y clasificación.
    """

    con_historial = [t for t in trabajos if t["_historial"]]
    modelos = sorted({t["modelo"] for t in con_historial})

    if not modelos:
        return False

    figura, ejes = plt.subplots(
        len(modelos),
        1,
        figsize=(10, 4 * len(modelos)),
        squeeze=False
    )

    for eje, modelo in zip(ejes[:, 0], modelos):

        grupo = [t for t in con_historial if t["modelo"] == modelo]

        for indice, trabajo in enumerate(grupo):

            filas = trabajo["_historial"]
            nombre_x = next(iter(filas[0]))
            x = [int(f[nombre_x]) for f in filas]
            color = f"C{indice % 10}"
            marcador = "o" if len(filas) == 1 else None
            etiqueta = trabajo["job_id"][:8]

            if trabajo["estado"] != "TERMINADO":
                etiqueta += f" ({trabajo['estado']})"

            for columna, estilo, sufijo in (
                ("train_loss", "-", "train"),
                ("val_loss", "--", "val")
            ):
                eje.plot(
                    x,
                    [float(f[columna]) for f in filas],
                    estilo,
                    color=color,
                    marker=marcador if sufijo == "train" else (
                        "x" if marcador else None
                    ),
                    label=f"{etiqueta} {sufijo}"
                )

        eje.set_title(modelo)
        eje.set_xlabel(next(iter(grupo[0]["_historial"][0])))
        eje.set_ylabel("pérdida")
        eje.grid(alpha=0.3)

        # Con muchos trabajos la leyenda taparía las curvas.
        if len(grupo) <= 12:
            eje.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))

    figura.tight_layout()

    escribir_atomico(
        destino,
        lambda t: figura.savefig(t, dpi=120, bbox_inches="tight")
    )

    plt.close(figura)

    return True


def main():

    analizador = argparse.ArgumentParser(
        description="Compara los entrenamientos guardados en runs/."
    )

    analizador.add_argument(
        "--runs",
        type=Path,
        default=Path(os.environ.get("RUTA_RUNS", RAIZ_PROYECTO / "runs"))
    )

    analizador.add_argument(
        "--salida",
        type=Path,
        default=RAIZ_PROYECTO / "resultados" / "comparativa"
    )

    argumentos = analizador.parse_args()

    trabajos, avisos = leer_trabajos(argumentos.runs)

    for aviso in avisos:
        print("Aviso:", aviso)

    if not trabajos:
        raise SystemExit(f"No hay trabajos en {argumentos.runs}")

    por_job = [fila_trabajo(t) for t in trabajos]
    por_modelo = filas_por_modelo(por_job)

    documento = "\n\n".join([
        "# Comparativa de entrenamientos",
        "## Por modelo",
        "Las métricas son las del mejor trabajo según la columna criterio.",
        tabla_markdown(por_modelo),
        "## Por trabajo",
        tabla_markdown(por_job)
    ]) + "\n"

    for nombre, texto in (
        ("por_job.csv", texto_csv(por_job)),
        ("por_modelo.csv", texto_csv(por_modelo)),
        ("comparativa.md", documento)
    ):
        escribir_atomico(
            argumentos.salida / nombre,
            lambda t, texto=texto: Path(t).write_text(texto, encoding="utf-8")
        )

    hay_figura = figura_curvas(
        trabajos,
        argumentos.salida / "curvas_combinadas.png"
    )

    print(f"Trabajos leídos: {len(trabajos)}")
    print(f"Resultados en: {argumentos.salida}")

    if not hay_figura:
        print("Ningún trabajo tiene historial: no se generó la figura.")


if __name__ == "__main__":
    main()
