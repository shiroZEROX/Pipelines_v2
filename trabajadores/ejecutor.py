
import json
import logging
import time

from pathlib import Path

import entrenamiento_pb2 as pb2

from modelos.regresion_lineal import entrenar_regresion
from modelos.mlp import entrenar_mlp
from modelos.cnn import entrenar_cnn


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


# =========================================================
# EJECUTAR ENTRENAMIENTO
# =========================================================

def ejecutar_trabajo(asignacion, stub, node_id):

    inicio = time.time()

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

    try:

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

        if tipo_modelo == 1:

            resultado = entrenar_regresion(
                configuracion=configuracion,
                version_datos=version_datos,
                semilla=semilla,
                callback_progreso=callback_progreso
            )

        elif tipo_modelo == 2:

            resultado = entrenar_mlp(
                configuracion=configuracion,
                version_datos=version_datos,
                semilla=semilla,
                callback_progreso=callback_progreso
            )

        elif tipo_modelo == 3:

            resultado = entrenar_cnn(
                configuracion=configuracion,
                version_datos=version_datos,
                semilla=semilla,
                callback_progreso=callback_progreso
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

        return {
            "exitoso": False,
            "metricas": {},
            "ruta_modelo": "",
            "mensaje_error": str(error),
            "tiempo_entrenamiento": tiempo_entrenamiento
        }