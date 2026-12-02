
import os
import sys
import time
import random
import uuid
import socket
import json
import logging
import threading

from pathlib import Path

import grpc

# =========================================================
# RUTAS E IMPORTACIONES
# =========================================================

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

# Módulos gRPC generados por Docker
import entrenamiento_pb2 as pb2
import entrenamiento_pb2_grpc as pb2_grpc

from trabajadores.ejecutor import ejecutar_trabajo


# =========================================================
# CONFIGURACIÓN DEL TRABAJADOR
# =========================================================

# modificar la dirección del coordinador para usar en otra pc colocar la ip de la pc donde se ejecuta el servidor
DIRECCION_COORDINADOR = os.environ.get(
    "DIRECCION_COORDINADOR",
    "localhost:50051"
)

INTERVALO_HEARTBEAT = 5

INTERVALO_SOLICITUD = 3

TIMEOUT_GRPC = 15

# Reintentos con backoff: se espera 1, 2, 4, 8... seg (maximo 20)
# mas un poco al azar (jitter) para que no reintenten todos al mismo tiempo
MAX_INTENTOS = 5
ESPERA_BASE = 1
ESPERA_MAXIMA = 20

# Solo se reintenta cuando el error es pasajero
CODIGOS_REINTENTO = (
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.RESOURCE_EXHAUSTED
)

# Archivo que se actualiza con cada heartbeat que llega bien,
# el healthcheck de docker lo revisa para saber si el nodo esta listo
ARCHIVO_SALUD = os.environ.get("ARCHIVO_SALUD", "/tmp/trabajador_listo")


# Identificador único para distinguir cada nodo
NODE_ID = os.environ.get(
    "NODE_ID",
    f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
)


# =========================================================
# REGISTRO DE ACTIVIDAD
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [TRABAJADOR] %(levelname)s: %(message)s"
)


# =========================================================
# RETRY CON BACKOFF Y JITTER
# =========================================================

def esperar_backoff(intento):

    espera = min(ESPERA_MAXIMA, ESPERA_BASE * (2 ** intento))

    time.sleep(espera + random.uniform(0, 1))


def llamar_con_reintento(metodo, solicitud, nombre):

    # Es seguro repetir la llamada porque el coordinador ya descarta
    # lo repetido (job_id y token), entonces no se duplica nada.

    for intento in range(MAX_INTENTOS):

        try:
            return metodo(solicitud, timeout=TIMEOUT_GRPC)

        except grpc.RpcError as error:

            ultimo = intento == MAX_INTENTOS - 1

            if error.code() not in CODIGOS_REINTENTO or ultimo:
                raise

            logging.warning(
                "%s fallo (%s), reintento %s de %s",
                nombre,
                error.code().name,
                intento + 1,
                MAX_INTENTOS - 1
            )

            esperar_backoff(intento)


# =========================================================
# CLASE PRINCIPAL DEL TRABAJADOR
# =========================================================

class Trabajador:

    def __init__(self, stub, pb2):

        self.stub = stub
        self.pb2 = pb2

        self.node_id = NODE_ID

        self.trabajo_actual = ""

        self.preparado = False

        self.ejecutando = True

        self.lock = threading.RLock()

        self.hilo_heartbeat = None

    # -----------------------------------------------------
    # OBTENER TRABAJO ACTUAL
    # -----------------------------------------------------

    def obtener_trabajo_actual(self):

        with self.lock:
            return self.trabajo_actual

    # -----------------------------------------------------
    # ACTUALIZAR TRABAJO ACTUAL
    # -----------------------------------------------------

    def establecer_trabajo_actual(self, job_id):

        with self.lock:
            self.trabajo_actual = job_id

    # -----------------------------------------------------
    # ENVIAR HEARTBEAT
    # -----------------------------------------------------

    def enviar_heartbeat(self):

        solicitud = self.pb2.Heartbeat(
            node_id=self.node_id,
            preparado=self.preparado,
            job_id_actual=self.obtener_trabajo_actual()
        )

        respuesta = self.stub.EnviarHeartbeat(
            solicitud,
            timeout=TIMEOUT_GRPC
        )

        # avisar al healthcheck que el nodo sigue listo
        if respuesta.aceptado and self.preparado:
            Path(ARCHIVO_SALUD).touch()

        return respuesta.aceptado

    # -----------------------------------------------------
    # HILO DE HEARTBEAT
    # -----------------------------------------------------

    def iniciar_heartbeat(self):

        def mantener_conexion():

            while self.ejecutando:

                try:

                    self.enviar_heartbeat()

                    logging.debug(
                        "Heartbeat enviado correctamente."
                    )

                except grpc.RpcError as error:

                    logging.warning(
                        "No se pudo enviar heartbeat: %s",
                        error.details()
                    )

                time.sleep(INTERVALO_HEARTBEAT)

        self.hilo_heartbeat = threading.Thread(
            target=mantener_conexion,
            name=f"heartbeat-{self.node_id}",
            daemon=True
        )

        self.hilo_heartbeat.start()

    # -----------------------------------------------------
    # REGISTRAR TRABAJADOR
    # -----------------------------------------------------

    def registrar(self):

        self.preparado = True

        try:

            aceptado = llamar_con_reintento(
                lambda solicitud, timeout: self.enviar_heartbeat(),
                None,
                "Registro"
            )

            if not aceptado:
                raise RuntimeError(
                    "El coordinador rechazó el registro del trabajador."
                )

            logging.info(
                "Trabajador registrado correctamente: %s",
                self.node_id
            )

        except grpc.RpcError as error:

            self.preparado = False

            raise RuntimeError(
                "No fue posible registrar el trabajador: "
                f"{error.details()}"
            ) from error

    # -----------------------------------------------------
    # SOLICITAR TRABAJO AL COORDINADOR
    # -----------------------------------------------------

    def solicitar_trabajo(self):

        solicitud = self.pb2.SolicitudNodo(
            node_id=self.node_id
        )

        respuesta = llamar_con_reintento(
            self.stub.SolicitarTrabajo,
            solicitud,
            "SolicitarTrabajo"
        )

        if not respuesta.disponible:
            return None

        return respuesta

    # -----------------------------------------------------
    # EJECUTAR TRABAJO
    # -----------------------------------------------------

    def procesar_trabajo(self, asignacion):

        job_id = asignacion.job_id

        self.establecer_trabajo_actual(job_id)

        logging.info(
            "Trabajo recibido: %s",
            job_id
        )

        exitoso = False

        metricas = {}

        ruta_modelo = ""

        mensaje_error = ""

        try:

            # El ejecutor realiza el pipeline completo
            # del modelo y devuelve sus resultados.

            resultado = ejecutar_trabajo(
                asignacion=asignacion,
                stub=self.stub,
                node_id=self.node_id
            )

            if not isinstance(resultado, dict):
                raise ValueError(
                    "El ejecutor debe devolver un diccionario."
                )

            exitoso = bool(
                resultado.get("exitoso", False)
            )

            metricas = resultado.get(
                "metricas",
                {}
            )

            ruta_modelo = resultado.get(
                "ruta_modelo",
                ""
            )

            mensaje_error = resultado.get(
                "mensaje_error",
                ""
            )

            if not isinstance(metricas, dict):
                raise ValueError(
                    "Las métricas deben estar en un diccionario."
                )

            if not exitoso and not mensaje_error:

                mensaje_error = (
                    "El ejecutor no pudo completar el entrenamiento."
                )

        except Exception as error:

            exitoso = False

            mensaje_error = str(error)

            logging.exception(
                "Error ejecutando el trabajo %s",
                job_id
            )

        finally:

            try:

                self.finalizar_trabajo(
                    asignacion=asignacion,
                    exitoso=exitoso,
                    metricas=metricas,
                    ruta_modelo=ruta_modelo,
                    mensaje_error=mensaje_error
                )

            finally:

                self.establecer_trabajo_actual("")

    # -----------------------------------------------------
    # INFORMAR FINALIZACIÓN AL COORDINADOR
    # -----------------------------------------------------

    def finalizar_trabajo(
        self,
        asignacion,
        exitoso,
        metricas,
        ruta_modelo,
        mensaje_error
    ):

        solicitud = self.pb2.ResultadoTrabajo(

            node_id=self.node_id,

            job_id=asignacion.job_id,

            token_asignacion=asignacion.token_asignacion,

            exitoso=exitoso,

            metricas_json=json.dumps(
                metricas
            ),

            ruta_modelo=ruta_modelo,

            mensaje_error=mensaje_error
        )

        try:

            # si se pierde este resultado se tendria que volver a
            # entrenar, por eso se reintenta
            respuesta = llamar_con_reintento(
                self.stub.FinalizarTrabajo,
                solicitud,
                "FinalizarTrabajo"
            )

            if respuesta.aceptado:

                logging.info(
                    "Trabajo %s finalizado: %s",
                    asignacion.job_id,
                    respuesta.mensaje
                )

            else:

                logging.warning(
                    "El coordinador rechazó el resultado de %s: %s",
                    asignacion.job_id,
                    respuesta.mensaje
                )

        except grpc.RpcError as error:

            logging.error(
                "No se pudo informar la finalización de %s: %s",
                asignacion.job_id,
                error.details()
            )

    # -----------------------------------------------------
    # CICLO PRINCIPAL DE TRABAJO
    # -----------------------------------------------------

    def ejecutar(self):

        logging.info(
            "Iniciando trabajador: %s",
            self.node_id
        )

        self.registrar()

        self.iniciar_heartbeat()

        logging.info(
            "Trabajador preparado. Esperando trabajos..."
        )

        try:

            while self.ejecutando:

                try:

                    asignacion = self.solicitar_trabajo()

                    if asignacion is None:

                        time.sleep(INTERVALO_SOLICITUD)

                        continue

                    self.procesar_trabajo(
                        asignacion
                    )

                except grpc.RpcError as error:

                    logging.error(
                        "Error de comunicación con el coordinador: %s",
                        error.details()
                    )

                    time.sleep(INTERVALO_SOLICITUD)

        except KeyboardInterrupt:

            logging.info(
                "Interrupción solicitada por el usuario."
            )

        finally:

            self.detener()

    # -----------------------------------------------------
    # DETENER TRABAJADOR
    # -----------------------------------------------------

    def detener(self):

        logging.info(
            "Deteniendo trabajador: %s",
            self.node_id
        )

        self.ejecutando = False

        self.preparado = False

        try:
            Path(ARCHIVO_SALUD).unlink()
        except OSError:
            pass

        try:

            self.enviar_heartbeat()

        except grpc.RpcError:
            pass

        if self.hilo_heartbeat is not None:

            self.hilo_heartbeat.join(
                timeout=INTERVALO_HEARTBEAT + 2
            )

        logging.info(
            "Trabajador detenido."
        )


# =========================================================
# INICIAR TRABAJADOR
# =========================================================

def iniciar_trabajador():

    logging.info(
        "Conectando con el coordinador: %s",
        DIRECCION_COORDINADOR
    )

    try:

        with grpc.insecure_channel(
            DIRECCION_COORDINADOR
        ) as canal:

            # si el coordinador todavia no arranca se sigue intentando
            # esperando cada vez un poco mas
            intento = 0

            while True:

                try:
                    grpc.channel_ready_future(canal).result(
                        timeout=10
                    )
                    break

                except grpc.FutureTimeoutError:

                    logging.warning(
                        "El coordinador no contesta, se vuelve a intentar."
                    )

                    esperar_backoff(min(intento, 4))

                    intento += 1

            stub = pb2_grpc.ServicioEntrenamientoStub(
                canal
            )

            trabajador = Trabajador(
                stub=stub,
                pb2=pb2
            )

            trabajador.ejecutar()

    except grpc.FutureTimeoutError:

        logging.error(
            "No se pudo establecer conexión con el coordinador. "
            "Comprueba que el servidor esté iniciado."
        )

    except grpc.RpcError as error:

        logging.error(
            "Error gRPC: %s",
            error.details()
        )

    except KeyboardInterrupt:

        logging.info(
            "Trabajador interrumpido."
        )

    except Exception:

        logging.exception(
            "Error al iniciar el trabajador."
        )


# =========================================================
# PUNTO DE ENTRADA
# =========================================================

if __name__ == "__main__":
    iniciar_trabajador()
