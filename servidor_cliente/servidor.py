import os
import sys
import json
import time
import logging
import threading

from pathlib import Path
from concurrent import futures

import grpc

# =========================================================
# RUTA E IMPORTACIONES
# =========================================================

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

# Módulos gRPC generados por Docker
import entrenamiento_pb2 as pb2
import entrenamiento_pb2_grpc as pb2_grpc

from servidor_cliente.gestor_trabajos import GestorTrabajos
from servidor_cliente.planificador import generar_combinaciones


# =========================================================
# CONFIGURACIÓN DEL COORDINADOR
# =========================================================

PUERTO = int(os.environ.get("PUERTO_COORDINADOR", "50051"))

MAX_TRABAJADORES_GRPC = 32

# Un trabajador sin heartbeat durante este tiempo se considera caído y
# su trabajo vuelve a la cola (el entrenamiento se reanuda desde su
# checkpoint). Los trabajadores envian heartbeat cada 5 s.
TIMEOUT_NODO = float(os.environ.get("TIMEOUT_NODO", "30"))

INTERVALO_VIGILANCIA = 5

# Tiempo maximo que puede tardar un trabajo segun su modelo (en seg).
# Si se pasa, el nodo esta muy lento y el trabajo se manda a otro.
# La cnn es la que mas tarda, por eso tiene mas tiempo.
PLAZOS_MODELO = {
    "REGRESION_LINEAL": float(os.environ.get("PLAZO_LINEAL", "300")),
    "MLP": float(os.environ.get("PLAZO_MLP", "1200")),
    "CNN": float(os.environ.get("PLAZO_CNN", "3600"))
}

# Aqui se guarda la cola y el estado de los trabajos
RUTA_ESTADO = os.environ.get(
    "RUTA_ESTADO",
    str(RAIZ_PROYECTO / "resultados" / "estado_coordinador.json")
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [COORDINADOR] %(levelname)s: %(message)s"
)


# =========================================================
# CONVERSIÓN DE TIPOS Y ESTADOS
# =========================================================

def convertir_tipo_modelo(tipo):

    equivalencias = {
        1: "REGRESION_LINEAL",
        2: "MLP",
        3: "CNN"
    }

    return equivalencias.get(tipo)


def convertir_estado(estado):

    equivalencias = {
        "PENDIENTE": pb2.PENDIENTE,
        "EJECUTANDO": pb2.EJECUTANDO,
        "TERMINADO": pb2.TERMINADO,
        "FALLIDO": pb2.FALLIDO,
        "REASIGNADO": pb2.REASIGNADO
    }

    return equivalencias.get(estado, pb2.PENDIENTE)


# =========================================================
# CREAR SERVICIO DEL COORDINADOR
# =========================================================

def crear_servicio(gestor):

    class ServicioCoordinador(
        pb2_grpc.ServicioEntrenamientoServicer
    ):

        def __init__(self):

            self.nodos = {}
            self.lock_nodos = threading.RLock()

            # para darle tiempo a los nodos de volver a mandar
            # heartbeat si el coordinador se reinicio
            self.hora_inicio = time.time()

            threading.Thread(
                target=self.vigilar_nodos,
                name="vigilante-nodos",
                daemon=True
            ).start()

        # -------------------------------------------------
        # REASIGNAR TRABAJOS DE NODOS CAIDOS
        # -------------------------------------------------

        def vigilar_nodos(self):

            while True:

                time.sleep(INTERVALO_VIGILANCIA)

                try:
                    self.reasignar_trabajos_huerfanos()
                except Exception:
                    logging.exception(
                        "Error al vigilar los trabajadores."
                    )

        def reasignar_trabajos_huerfanos(self):

            ahora = time.time()

            for trabajo in gestor.listar_trabajos():

                if trabajo["estado"] != "EJECUTANDO":
                    continue

                with self.lock_nodos:
                    nodo = self.nodos.get(trabajo["nodo_asignado"])

                # recien reiniciado el coordinador todavia no conoce a
                # los nodos, se espera a que manden su heartbeat
                if (
                    nodo is None
                    and ahora - self.hora_inicio <= TIMEOUT_NODO
                ):
                    continue

                if (
                    nodo is not None
                    and ahora - nodo["ultimo_heartbeat"] <= TIMEOUT_NODO
                ):

                    # el nodo sigue vivo, pero se revisa que el trabajo
                    # no se haya pasado del plazo de su modelo
                    plazo = PLAZOS_MODELO.get(trabajo["tipo_modelo"], 3600)

                    hora = trabajo.get("hora_asignacion") or ahora

                    if ahora - hora <= plazo:
                        continue

                    motivo = (
                        f"Se paso del plazo de {int(plazo)} seg en el "
                        f"nodo {trabajo['nodo_asignado']}."
                    )

                else:

                    motivo = (
                        f"El nodo {trabajo['nodo_asignado']} dejó de "
                        "responder."
                    )

                if gestor.reasignar_trabajo(trabajo["job_id"], motivo):

                    logging.warning(
                        "Trabajo %s reasignado: %s",
                        trabajo["job_id"],
                        motivo
                    )

        # -------------------------------------------------
        # RECIBIR ENTRENAMIENTO INDIVIDUAL
        # -------------------------------------------------

        def EnviarEntrenamiento(self, request, context):

            tipo = convertir_tipo_modelo(request.tipo_modelo)

            if tipo is None:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "Modelo no soportado."
                )

            try:
                configuracion = json.loads(
                    request.configuracion_json or "{}"
                )

                if not isinstance(configuracion, dict):
                    raise ValueError(
                        "La configuración debe ser un objeto."
                    )

            except (json.JSONDecodeError, ValueError) as error:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    str(error)
                )

            if not request.version_datos:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "Debe especificar la versión de los datos."
                )

            job_id, ya_existia = gestor.crear_trabajo(
                tipo_modelo=tipo,
                configuracion=configuracion,
                version_datos=request.version_datos,
                semilla=request.semilla
            )

            trabajo = gestor.obtener_trabajo(job_id)

            logging.info(
                "Trabajo recibido: %s",
                job_id
            )

            return pb2.RespuestaTrabajo(
                job_id=job_id,
                estado=trabajo["estado"],
                ya_existia=ya_existia,
                mensaje=(
                    "El trabajo ya existía."
                    if ya_existia
                    else "Trabajo agregado a la cola."
                )
            )

        # -------------------------------------------------
        # RECIBIR GRID SEARCH
        # -------------------------------------------------

        def EnviarGridSearch(self, request, context):

            tipo = convertir_tipo_modelo(request.tipo_modelo)

            if tipo is None:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "Modelo no soportado."
                )

            try:
                espacio = json.loads(
                    request.espacio_busqueda_json
                )

                configuracion_base = json.loads(
                    request.configuracion_base_json or "{}"
                )

                if not isinstance(configuracion_base, dict):
                    raise ValueError(
                        "La configuración base debe ser un objeto."
                    )

                combinaciones = generar_combinaciones(espacio)

            except (json.JSONDecodeError, ValueError) as error:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    str(error)
                )

            trabajos = []

            for combinacion in combinaciones:

                configuracion = dict(configuracion_base)
                configuracion.update(combinacion)

                trabajos.append({
                    "tipo_modelo": tipo,
                    "configuracion": configuracion,
                    "version_datos": request.version_datos,
                    "semilla": request.semilla
                })

            lote_id, job_ids = gestor.crear_lote(trabajos)

            logging.info(
                "Grid Search creado: %s (%s trabajos)",
                lote_id,
                len(job_ids)
            )

            return pb2.RespuestaLote(
                lote_id=lote_id,
                job_ids=job_ids,
                total_trabajos=len(job_ids),
                mensaje="Grid Search agregado a la cola."
            )

        # -------------------------------------------------
        # CONSULTAR UN TRABAJO
        # -------------------------------------------------

        def ConsultarTrabajo(self, request, context):

            trabajo = gestor.obtener_trabajo(request.job_id)

            if trabajo is None:
                context.abort(
                    grpc.StatusCode.NOT_FOUND,
                    "No se encontró el trabajo."
                )

            return pb2.EstadoTrabajo(
                job_id=trabajo["job_id"],
                estado=convertir_estado(trabajo["estado"]),
                tipo_modelo=trabajo["tipo_modelo"],
                nodo_asignado=trabajo["nodo_asignado"],
                configuracion_json=json.dumps(
                    trabajo["configuracion"]
                ),
                metricas_json=json.dumps(
                    trabajo["metricas"]
                ),
                ruta_modelo=trabajo["ruta_modelo"],
                mensaje_error=trabajo["mensaje_error"],
                progreso=trabajo["progreso"],
                epoca_actual=trabajo["epoca_actual"],
                total_epocas=trabajo["total_epocas"]
            )

        # -------------------------------------------------
        # CONSULTAR UN LOTE
        # -------------------------------------------------

        def ConsultarLote(self, request, context):

            lote = gestor.obtener_lote(request.lote_id)

            if lote is None:
                context.abort(
                    grpc.StatusCode.NOT_FOUND,
                    "No se encontró el lote."
                )

            estados = []
            mejor_job_id = ""
            mejores_metricas = {}
            mejor_configuracion = {}
            mejor_valor = None
            completo = True

            for job_id in lote["job_ids"]:

                trabajo = gestor.obtener_trabajo(job_id)

                if trabajo is None:
                    completo = False
                    continue

                if trabajo["estado"] != "TERMINADO":
                    completo = False

                estados.append(
                    pb2.EstadoTrabajo(
                        job_id=trabajo["job_id"],
                        estado=convertir_estado(
                            trabajo["estado"]
                        ),
                        tipo_modelo=trabajo["tipo_modelo"],
                        nodo_asignado=trabajo["nodo_asignado"],
                        configuracion_json=json.dumps(
                            trabajo["configuracion"]
                        ),
                        metricas_json=json.dumps(
                            trabajo["metricas"]
                        ),
                        ruta_modelo=trabajo["ruta_modelo"],
                        mensaje_error=trabajo["mensaje_error"],
                        progreso=trabajo["progreso"],
                        epoca_actual=trabajo["epoca_actual"],
                        total_epocas=trabajo["total_epocas"]
                    )
                )

                if trabajo["estado"] != "TERMINADO":
                    continue

                metricas = trabajo["metricas"]

                if trabajo["tipo_modelo"] == "CNN":
                    valor = metricas.get("validation_accuracy")
                else:
                    valor = metricas.get("validation_rmse")

                if valor is None:
                    continue

                if mejor_valor is None:
                    es_mejor = True
                elif trabajo["tipo_modelo"] == "CNN":
                    es_mejor = valor > mejor_valor
                else:
                    es_mejor = valor < mejor_valor

                if es_mejor:
                    mejor_valor = valor
                    mejor_job_id = job_id
                    mejores_metricas = metricas
                    mejor_configuracion = trabajo["configuracion"]

            return pb2.ResultadoLote(
                lote_id=request.lote_id,
                trabajos=estados,
                mejor_job_id=mejor_job_id,
                mejor_configuracion_json=json.dumps(
                    mejor_configuracion
                ),
                mejores_metricas_json=json.dumps(
                    mejores_metricas
                ),
                completo=completo
            )

        # -------------------------------------------------
        # SOLICITAR TRABAJO DESDE UN TRABAJADOR
        # -------------------------------------------------

        def SolicitarTrabajo(self, request, context):

            if not request.node_id:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "El trabajador debe proporcionar su node_id."
                )

            with self.lock_nodos:

                nodo = self.nodos.get(request.node_id)

                if nodo is None or not nodo["preparado"]:
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        "El trabajador no está preparado."
                    )

                nodo["ultimo_heartbeat"] = time.time()

            trabajo = gestor.obtener_siguiente_trabajo(
                request.node_id
            )

            if trabajo is None:
                return pb2.AsignacionTrabajo(
                    disponible=False
                )

            logging.info(
                "Trabajo %s asignado al nodo %s",
                trabajo["job_id"],
                request.node_id
            )

            return pb2.AsignacionTrabajo(
                disponible=True,
                job_id=trabajo["job_id"],
                tipo_modelo=getattr(
                    pb2,
                    trabajo["tipo_modelo"]
                ),
                configuracion_json=json.dumps(
                    trabajo["configuracion"]
                ),
                version_datos=trabajo["version_datos"],
                semilla=trabajo["semilla"],
                version_asignacion=trabajo["version_asignacion"],
                token_asignacion=trabajo["token_asignacion"]
            )

        # -------------------------------------------------
        # RECIBIR HEARTBEAT
        # -------------------------------------------------

        def EnviarHeartbeat(self, request, context):

            if not request.node_id:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "node_id vacío."
                )

            with self.lock_nodos:

                if request.node_id not in self.nodos:
                    gestor.registrar_evento(
                        f"nodo conectado: {request.node_id}"
                    )

                self.nodos[request.node_id] = {
                    "preparado": request.preparado,
                    "ultimo_heartbeat": time.time(),
                    "job_id_actual": request.job_id_actual
                }

            return pb2.Confirmacion(
                aceptado=True,
                mensaje="Heartbeat recibido."
            )

        # -------------------------------------------------
        # ACTUALIZAR PROGRESO
        # -------------------------------------------------

        def ActualizarProgreso(self, request, context):

            aceptado = gestor.actualizar_progreso(
                request.job_id,
                request.node_id,
                request.token_asignacion,
                request.epoca_actual,
                request.total_epocas,
                request.perdida,
                request.progreso
            )

            return pb2.Confirmacion(
                aceptado=aceptado,
                mensaje=(
                    "Progreso actualizado."
                    if aceptado
                    else "La asignación ya no es válida."
                )
            )

        # -------------------------------------------------
        # FINALIZAR TRABAJO
        # -------------------------------------------------

        def FinalizarTrabajo(self, request, context):

            try:
                metricas = json.loads(
                    request.metricas_json or "{}"
                )

                if not isinstance(metricas, dict):
                    raise ValueError(
                        "Las métricas deben ser un objeto."
                    )

            except (json.JSONDecodeError, ValueError) as error:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    str(error)
                )

            aceptado, mensaje = gestor.finalizar_trabajo(
                request.job_id,
                request.node_id,
                request.token_asignacion,
                request.exitoso,
                metricas,
                request.ruta_modelo,
                request.mensaje_error
            )

            logging.info(
                "Finalización recibida: %s | %s",
                request.job_id,
                mensaje
            )

            return pb2.Confirmacion(
                aceptado=aceptado,
                mensaje=mensaje
            )

        # -------------------------------------------------
        # COMPROBAR SALUD DE UN TRABAJADOR
        # -------------------------------------------------

        def ComprobarSalud(self, request, context):

            with self.lock_nodos:
                nodo = self.nodos.get(request.node_id)

            saludable = (
                nodo is not None
                and nodo["preparado"]
                and time.time() - nodo["ultimo_heartbeat"] < 30
            )

            return pb2.EstadoSalud(
                saludable=saludable,
                mensaje=(
                    "Nodo saludable."
                    if saludable
                    else "Nodo no disponible."
                )
            )

        # -------------------------------------------------
        # FOTO DEL SISTEMA PARA EL DASHBOARD
        # -------------------------------------------------

        def armar_foto(self):

            ahora = time.time()
            trabajos = gestor.listar_trabajos()

            conteo = {
                "PENDIENTE": 0,
                "EJECUTANDO": 0,
                "TERMINADO": 0,
                "FALLIDO": 0,
                "REASIGNADO": 0
            }

            lista = []

            for t in trabajos:

                conteo[t["estado"]] = conteo.get(t["estado"], 0) + 1

                metricas = t["metricas"] or {}

                if t["tipo_modelo"] == "CNN":
                    metrica = metricas.get("validation_accuracy")
                    nombre_metrica = "exactitud val"
                else:
                    metrica = metricas.get("validation_rmse")
                    nombre_metrica = "rmse val"

                lista.append({
                    "job_id": t["job_id"][:12],
                    "modelo": t["tipo_modelo"],
                    "estado": t["estado"],
                    "nodo": t["nodo_asignado"],
                    "epoca": t["epoca_actual"],
                    "total_epocas": t["total_epocas"],
                    "perdida": metricas.get("perdida_actual"),
                    # los modelos mandan el avance de 0 a 100
                    "progreso": (
                        1.0 if t["estado"] == "TERMINADO"
                        else min(t["progreso"] / 100.0, 1.0)
                    ),
                    "metrica": metrica if t["estado"] == "TERMINADO" else None,
                    "nombre_metrica": nombre_metrica,
                    "reasignaciones": t.get("reasignaciones", 0)
                })

            # los trabajos que ya se reasignaron alguna vez
            conteo["REASIGNADOS_TOTAL"] = sum(
                1 for t in trabajos if t.get("reasignaciones", 0) > 0
            )

            nodos = []

            with self.lock_nodos:
                copia_nodos = dict(self.nodos)

            for node_id, nodo in sorted(copia_nodos.items()):

                silencio = ahora - nodo["ultimo_heartbeat"]

                vivo = nodo["preparado"] and silencio <= TIMEOUT_NODO

                nodos.append({
                    "node_id": node_id,
                    "vivo": vivo,
                    "segundos_sin_heartbeat": round(silencio, 1),
                    "trabajos": [
                        t["job_id"][:12] for t in trabajos
                        if t["estado"] == "EJECUTANDO"
                        and t["nodo_asignado"] == node_id
                    ]
                })

            return {
                "hora": time.strftime("%H:%M:%S"),
                "conteo": conteo,
                "nodos": nodos,
                "trabajos": lista,
                "eventos": gestor.ultimos_eventos()
            }

        def ObservarSistema(self, request, context):

            intervalo = max(request.intervalo_ms or 1000, 300) / 1000

            # se manda una foto cada intervalo mientras el dashboard
            # siga conectado
            while context.is_active():

                yield pb2.FotoSistema(
                    foto_json=json.dumps(self.armar_foto())
                )

                time.sleep(intervalo)

    return ServicioCoordinador()


# =========================================================
# INICIAR COORDINADOR
# =========================================================

def servir():

    servidor = None

    try:

        gestor = GestorTrabajos(ruta_estado=RUTA_ESTADO)

        servidor = grpc.server(
            futures.ThreadPoolExecutor(
                max_workers=MAX_TRABAJADORES_GRPC
            )
        )

        servicio = crear_servicio(gestor)

        pb2_grpc.add_ServicioEntrenamientoServicer_to_server(
            servicio,
            servidor
        )

        direccion = f"0.0.0.0:{PUERTO}"

        if servidor.add_insecure_port(direccion) == 0:
            raise RuntimeError(
                f"No se pudo abrir el puerto {PUERTO}."
            )

        servidor.start()

        logging.info(
            "Coordinador gRPC iniciado en %s",
            direccion
        )

        logging.info(
            "Esperando solicitudes del cliente y trabajadores..."
        )

        servidor.wait_for_termination()

    except KeyboardInterrupt:
        logging.info("Se solicitó detener el coordinador.")

    finally:

        if servidor is not None:
            servidor.stop(grace=5).wait()

        logging.info("Coordinador detenido.")


if __name__ == "__main__":
    servir()
