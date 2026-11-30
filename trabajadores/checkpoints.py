import os
import hashlib
import tempfile
from pathlib import Path

import joblib


# Carpeta donde se almacenan los checkpoints
RUTA_CHECKPOINTS = (
    Path(__file__).resolve().parent.parent
    / "resultados"
    / "checkpoints"
)


def obtener_ruta_checkpoint(job_id):
    """
    Obtiene la ruta del checkpoint de un trabajo.
    """

    if not job_id:
        raise ValueError("El job_id no puede estar vacío.")

    identificador = hashlib.sha256(
        str(job_id).encode("utf-8")
    ).hexdigest()

    return RUTA_CHECKPOINTS / f"{identificador}.joblib"


def guardar_checkpoint(job_id, estado):
    """
    Guarda el estado de un entrenamiento de forma atómica.
    """

    if not isinstance(estado, dict):
        raise TypeError("El estado debe ser un diccionario.")

    campos_requeridos = [
        "tipo_modelo",
        "epoca_actual",
        "total_epocas",
        "estado_modelo"
    ]

    for campo in campos_requeridos:
        if campo not in estado:
            raise ValueError(
                f"Falta el campo obligatorio: {campo}"
            )

    RUTA_CHECKPOINTS.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_final = obtener_ruta_checkpoint(job_id)
    archivo_temporal = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=RUTA_CHECKPOINTS,
            suffix=".tmp",
            delete=False
        ) as archivo:
            archivo_temporal = archivo.name

        joblib.dump(estado, archivo_temporal)

        os.replace(
            archivo_temporal,
            ruta_final
        )

        return str(ruta_final)

    finally:
        if (
            archivo_temporal
            and os.path.exists(archivo_temporal)
        ):
            os.remove(archivo_temporal)


def cargar_checkpoint(job_id):
    """
    Recupera el estado de un entrenamiento.

    Devuelve None si no existe un checkpoint.
    """

    ruta = obtener_ruta_checkpoint(job_id)

    if not ruta.exists():
        return None

    estado = joblib.load(ruta)

    if not isinstance(estado, dict):
        raise ValueError("El checkpoint no tiene un formato válido.")

    return estado


def eliminar_checkpoint(job_id):
    """
    Elimina el checkpoint de un trabajo.
    """

    ruta = obtener_ruta_checkpoint(job_id)

    if ruta.exists():
        ruta.unlink()
        return True

    return False