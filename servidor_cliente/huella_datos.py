"""
Huella del contenido de los datos procesados.

La etiqueta de version que escribe el usuario ("v1", "v2") no cambia
cuando cambian los archivos. Si el job_id solo dependiera de ella, un
CSV regenerado devolveria los resultados viejos guardados en
runs/<job_id>/. La huella se agrega a la etiqueta ("v2@3fa9c1d20b7e")
para que el job_id cambie cuando cambian los datos.
"""

import hashlib
import logging
import threading

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_PROCESADOS = RAIZ_PROYECTO / "datos" / "procesados"

ARCHIVOS = ("objetos.csv", "recortes.npy")

SEPARADOR = "@"

_cache = {}
_lock = threading.Lock()


def _huella_archivo(ruta):

    estado = ruta.stat()
    clave = (str(ruta), estado.st_mtime_ns, estado.st_size)

    with _lock:
        if clave in _cache:
            return _cache[clave]

    resumen = hashlib.sha256()

    with open(ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            resumen.update(bloque)

    with _lock:
        _cache[clave] = resumen.hexdigest()

    return _cache[clave]


def huella_datos(ruta_procesados=None):
    """Huella de 12 caracteres, o None si no hay datos accesibles."""

    ruta_procesados = Path(ruta_procesados or RUTA_PROCESADOS)

    partes = []

    for nombre in ARCHIVOS:

        ruta = ruta_procesados / nombre

        if ruta.exists():
            partes.append(f"{nombre}:{_huella_archivo(ruta)}")

    if not partes:
        return None

    return hashlib.sha256(
        "|".join(partes).encode("utf-8")
    ).hexdigest()[:12]


def etiquetar_version(version_datos, ruta_procesados=None):
    """'v2' -> 'v2@<huella>'. Idempotente; sin datos deja la etiqueta."""

    if SEPARADOR in version_datos:
        return version_datos

    huella = huella_datos(ruta_procesados)

    if huella is None:

        logging.warning(
            "Sin datos accesibles para calcular la huella: "
            "el job_id solo depende de la etiqueta '%s'.",
            version_datos
        )

        return version_datos

    return f"{version_datos}{SEPARADOR}{huella}"


def verificar_version(version_datos, ruta_procesados=None):
    """
    En el trabajador: falla si los datos locales no son los que
    fijo el coordinador al crear el trabajo.
    """

    if SEPARADOR not in version_datos:
        return

    esperada = version_datos.rsplit(SEPARADOR, 1)[1]
    local = huella_datos(ruta_procesados)

    if local != esperada:

        raise ValueError(
            f"Los datos locales ({local}) no coinciden con los del "
            f"trabajo ({esperada}). Regenera o monta los mismos datos."
        )
