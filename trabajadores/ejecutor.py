
import json
import logging
import time

from datetime import datetime, timezone
from pathlib import Path

import entrenamiento_pb2 as pb2

from modelos.regresion_lineal import entrenar_regresion
from modelos.mlp import entrenar_mlp
from modelos.cnn import entrenar_cnn
from trabajadores import historial
from servidor_cliente.huella_datos import verificar_version


# =========================================================
# CONFIGURACIÓN
# =========================================================

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [EJECUTOR] %(levelname)s: %(message)s"
)


# =========================================================
# IDENTIFICAR EL MODELO
# =========================================================

MODELOS = {
    1: "REGRESION_LINEAL",
    2: "MLP",
    3: "CNN"
}


# =========================================================
# ENVIAR PROGRESO AL COORDINADOR
# =========================================================

def reportar_progreso(
    stub,
    node_id,
    asignacion,
    epoca_actual,
    total_epocas,
    perdida,
    progreso
):

    solicitud = pb2.Progreso(
        node_id=node_id,
        job_id=asignacion.job_id,
        token_asignacion=asignacion.token_asignacion,
        epoca_actual=int(epoca_actual),
        total_epocas=int(total_epocas),
        perdida=float(perdida),
        progreso=float(progreso)
    )

    respuesta = stub.ActualizarProgreso(
        solicitud,
        timeout=15
    )

    if not respuesta.aceptado:

        logging.warning(
            "El coordinador rechazó el progreso del trabajo %s.",
            asignacion.job_id
        )

    return respuesta.aceptado


def ahora_iso():

    return datetime.now(timezone.utc).isoformat()


def resultado_guardado(job_id, resumen):
    """
    Respuesta para un trabajo que ya estaba terminado.
    """

    ruta_modelo = (
        historial.directorio_trabajo(job_id)
        / resumen["archivos"]["modelo"]
    )

    if not ruta_modelo.exists():

        raise FileNotFoundError(
            f"Existe resumen.json pero falta el modelo: {ruta_modelo}"
        )

    return {
        "exitoso": True,
        "metricas": resumen["metricas_finales"],
        "ruta_modelo": str(ruta_modelo),
        "mensaje_error": "",
        "tiempo_entrenamiento": resumen["tiempo_total_s"]
    }


# =========================================================
# EJECUTAR ENTRENAMIENTO
# =========================================================

def ejecutar_trabajo(asignacion, stub, node_id):

    inicio = time.time()
    inicio_iso = ahora_iso()

    job_id = asignacion.job_id
    tipo_modelo = asignacion.tipo_modelo

    nombre_modelo = MODELOS.get(tipo_modelo)

    logging.info(
        "Iniciando trabajo %s | Modelo: %s",
        job_id,
        nombre_modelo
    )

    if nombre_modelo is None:

        raise ValueError(
            f"Tipo de modelo no soportado: {tipo_modelo}"
        )

    # Metadatos comunes a resumen.json y fallo.json
    metadatos = {
        "job_id": job_id,
        "modelo": nombre_modelo,
        "configuracion_json": asignacion.configuracion_json,
        "version_datos": asignacion.version_datos,
        "semilla": asignacion.semilla,
        "worker_id": node_id,
        "inicio": inicio_iso
    }

    try:

        # -------------------------------------------------
        # NO REENTRENAR UN TRABAJO YA TERMINADO
        # -------------------------------------------------

        resumen_previo = historial.cargar_resumen(job_id)

        if resumen_previo is not None:

            logging.info(
                "Trabajo %s ya terminado: se devuelve lo guardado.",
                job_id
            )

            return resultado_guardado(job_id, resumen_previo)

        # -------------------------------------------------
        # LEER CONFIGURACIÓN
        # -------------------------------------------------

        configuracion = json.loads(
            asignacion.configuracion_json or "{}"
        )

        if not isinstance(configuracion, dict):

            raise ValueError(
                "La configuración recibida debe ser un objeto JSON."
            )

        version_datos = asignacion.version_datos
        semilla = asignacion.semilla

        # No entrenar con datos distintos a los que fijaron el job_id.
        verificar_version(version_datos)

        # -------------------------------------------------
        # CALLBACK DE PROGRESO
        # -------------------------------------------------

        def callback_progreso(
            epoca_actual,
            total_epocas,
            perdida,
            progreso
        ):

            try:

                reportar_progreso(
                    stub=stub,
                    node_id=node_id,
                    asignacion=asignacion,
                    epoca_actual=epoca_actual,
                    total_epocas=total_epocas,
                    perdida=perdida,
                    progreso=progreso
                )

            except Exception as error:

                logging.warning(
                    "No se pudo actualizar el progreso de %s: %s",
                    job_id,
                    error
                )

        # -------------------------------------------------
        # SELECCIONAR Y EJECUTAR MODELO
        # -------------------------------------------------

        def callback_historial(filas):

            try:

                historial.guardar_historial(job_id, filas)

            except OSError as error:

                logging.warning(
                    "No se pudo guardar el historial parcial de %s: %s",
                    job_id,
                    error
                )

        if tipo_modelo == 1:

            resultado = entrenar_regresion(
                configuracion=configuracion,
                version_datos=version_datos,
                semilla=semilla,
                callback_progreso=callback_progreso,
                callback_historial=callback_historial
            )

        elif tipo_modelo == 2:

            resultado = entrenar_mlp(
                configuracion=configuracion,
                version_datos=version_datos,
                semilla=semilla,
                callback_progreso=callback_progreso,
                callback_historial=callback_historial
            )

        elif tipo_modelo == 3:

            resultado = entrenar_cnn(
                configuracion=configuracion,
                version_datos=version_datos,
                semilla=semilla,
                callback_progreso=callback_progreso,
                callback_historial=callback_historial
            )

        else:

            raise ValueError(
                "No existe un ejecutor para el modelo solicitado."
            )

        # -------------------------------------------------
        # MEDIR TIEMPO DE ENTRENAMIENTO
        # -------------------------------------------------

        tiempo_entrenamiento = time.time() - inicio

        # -------------------------------------------------
        # VALIDAR RESULTADO
        # -------------------------------------------------

        if not isinstance(resultado, dict):

            raise ValueError(
                "El modelo debe devolver un diccionario de resultados."
            )

        metricas = resultado.get("metricas", {})
        ruta_modelo = resultado.get("ruta_modelo", "")

        if not isinstance(metricas, dict):

            raise ValueError(
                "Las métricas del modelo deben ser un diccionario."
            )

        if not ruta_modelo:

            raise ValueError(
                "El modelo no proporcionó la ruta donde se guardó."
            )

        if not Path(ruta_modelo).exists():

            raise FileNotFoundError(
                f"No se encontró el modelo guardado: {ruta_modelo}"
            )

        # -------------------------------------------------
        # GUARDAR RESULTADOS EN runs/<job_id>/
        # -------------------------------------------------

        filas = resultado["historial"]

        historial.guardar_historial(job_id, filas)

        ruta_modelo = historial.guardar_modelo(job_id, ruta_modelo)

        historial.guardar_curvas(
            job_id,
            filas,
            f"{nombre_modelo} · {job_id[:12]}"
        )

        directorio = historial.directorio_trabajo(job_id)

        metricas["ruta_resultados"] = historial.ruta_relativa(directorio)

        tiempo_entrenamiento = time.time() - inicio

        historial.guardar_resumen(job_id, {
            **metadatos,
            "hiperparametros": resultado["hiperparametros"],
            "fin": ahora_iso(),
            "tiempo_total_s": tiempo_entrenamiento,
            "estado": "TERMINADO",
            "reanudado_desde_epoca": resultado["reanudado_desde"],
            "epocas_registradas": len(filas),
            "historial_completo": (
                len(filas) == resultado["epocas_totales"]
            ),
            "metricas_finales": metricas,
            "archivos": {
                "historial": "historial.csv" if filas else None,
                "curvas": "curvas.png",
                "modelo": ruta_modelo.name
            }
        })

        logging.info(
            "Trabajo %s completado en %.2f segundos.",
            job_id,
            tiempo_entrenamiento
        )

        return {
            "exitoso": True,
            "metricas": metricas,
            "ruta_modelo": str(ruta_modelo),
            "mensaje_error": "",
            "tiempo_entrenamiento": tiempo_entrenamiento
        }

    except Exception as error:

        tiempo_entrenamiento = time.time() - inicio

        logging.exception(
            "Error durante la ejecución del trabajo %s.",
            job_id
        )

        try:

            historial.guardar_fallo(job_id, {
                **metadatos,
                "fin": ahora_iso(),
                "tiempo_total_s": tiempo_entrenamiento,
                "estado": "FALLIDO",
                "mensaje_error": str(error)
            })

        except Exception:

            logging.exception(
                "No se pudo registrar el fallo del trabajo %s.",
                job_id
            )

        return {
            "exitoso": False,
            "metricas": {},
            "ruta_modelo": "",
            "mensaje_error": str(error),
            "tiempo_entrenamiento": tiempo_entrenamiento
        }