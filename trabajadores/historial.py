"""
Persistencia de cada entrenamiento en runs/<job_id>/.

Archivos de un trabajo terminado:
    historial.csv   una fila por época (o iteración en regresión lineal)
    curvas.png      pérdida de entrenamiento y validación
    modelo.pt       (torch) o modelo.joblib (scikit-learn)
    resumen.json    metadatos y métricas finales

resumen.json se escribe al final: su presencia indica que el trabajo
terminó y evita que se vuelva a entrenar. Un trabajo fallido deja
fallo.json (estado FALLIDO) y puede reintentarse.
"""

import csv
import json
import math
import os
import re
import shutil
import tempfile

from pathlib import Path


RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_RUNS = Path(
    os.environ.get("RUTA_RUNS", RAIZ_PROYECTO / "runs")
).resolve()

PATRON_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def escribir_atomico(ruta_destino, escribir):
    """
    Ejecuta escribir(ruta_temporal) y renombra el resultado al destino.
    """

    ruta_destino = Path(ruta_destino)
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)

    descriptor, ruta_temporal = tempfile.mkstemp(
        prefix=".tmp_",
        suffix=ruta_destino.suffix,
        dir=ruta_destino.parent
    )

    os.close(descriptor)

    try:
        escribir(ruta_temporal)

        # mkstemp crea el archivo con permisos 0600.
        os.chmod(ruta_temporal, 0o644)

        os.replace(ruta_temporal, ruta_destino)

    finally:
        if os.path.exists(ruta_temporal):
            os.remove(ruta_temporal)


def limpiar_json(valor):
    """
    Sustituye NaN e infinito por None para producir JSON válido.
    """

    if isinstance(valor, dict):
        return {clave: limpiar_json(v) for clave, v in valor.items()}

    if isinstance(valor, (list, tuple)):
        return [limpiar_json(v) for v in valor]

    if isinstance(valor, float) and not math.isfinite(valor):
        return None

    return valor


def guardar_json(ruta, contenido):

    def escribir(temporal):
        with open(temporal, "w", encoding="utf-8") as archivo:
            json.dump(
                limpiar_json(contenido),
                archivo,
                ensure_ascii=False,
                indent=2,
                allow_nan=False
            )

    escribir_atomico(ruta, escribir)


def directorio_trabajo(job_id):

    if not PATRON_JOB_ID.fullmatch(str(job_id)):
        raise ValueError(f"job_id no válido: {job_id!r}")

    return RUTA_RUNS / job_id


def ruta_relativa(ruta):
    """
    Ruta relativa al proyecto, igual dentro y fuera del contenedor.
    """

    try:
        return str(Path(ruta).relative_to(RAIZ_PROYECTO))

    except ValueError:
        return str(ruta)


def cargar_resumen(job_id):
    """
    Devuelve el resumen de un trabajo terminado o None si no existe.
    """

    ruta = directorio_trabajo(job_id) / "resumen.json"

    if not ruta.exists():
        return None

    with open(ruta, encoding="utf-8") as archivo:
        return json.load(archivo)


def guardar_historial(job_id, filas):

    if not filas:
        return

    def escribir(temporal):
        with open(temporal, "w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
            escritor.writeheader()
            escritor.writerows(filas)

    escribir_atomico(
        directorio_trabajo(job_id) / "historial.csv",
        escribir
    )


def guardar_curvas(job_id, filas, titulo):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    figura, eje = plt.subplots(figsize=(8, 5))

    try:
        if filas:
            nombre_x = next(iter(filas[0]))
            x = [fila[nombre_x] for fila in filas]
            marcador = "o" if len(filas) == 1 else None

            eje.plot(
                x,
                [fila["train_loss"] for fila in filas],
                label="train_loss",
                marker=marcador
            )

            eje.plot(
                x,
                [fila["val_loss"] for fila in filas],
                label="val_loss",
                marker=marcador,
                linestyle="--"
            )

            eje.set_xlabel(nombre_x)
            eje.legend()

        else:
            eje.text(
                0.5,
                0.5,
                "Sin historial por época",
                ha="center",
                va="center",
                transform=eje.transAxes
            )

        eje.set_ylabel("pérdida")
        eje.set_title(titulo)
        eje.grid(alpha=0.3)
        figura.tight_layout()

        escribir_atomico(
            directorio_trabajo(job_id) / "curvas.png",
            lambda temporal: figura.savefig(temporal, dpi=120)
        )

    finally:
        plt.close(figura)


def guardar_modelo(job_id, ruta_origen):
    """
    Copia el modelo entrenado a runs/<job_id>/modelo.<ext>.
    """

    ruta_origen = Path(ruta_origen)

    extension = (
        ".pt" if ruta_origen.suffix in (".pt", ".pth")
        else ruta_origen.suffix
    )

    destino = directorio_trabajo(job_id) / f"modelo{extension}"

    escribir_atomico(
        destino,
        lambda temporal: shutil.copyfile(ruta_origen, temporal)
    )

    return destino


def guardar_resumen(job_id, resumen):

    directorio = directorio_trabajo(job_id)

    guardar_json(directorio / "resumen.json", resumen)

    # Un reintento exitoso deja obsoleto el registro del fallo anterior.
    (directorio / "fallo.json").unlink(missing_ok=True)


def guardar_fallo(job_id, datos):

    guardar_json(directorio_trabajo(job_id) / "fallo.json", datos)
