import hashlib
import json
import logging
import os
import queue
import tempfile
import threading
import time
import uuid
from collections import deque
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from servidor_cliente.huella_datos import etiquetar_version


class GestorTrabajos:

    def __init__(self, ruta_estado=None):
        self.cola = queue.Queue()
        self.trabajos = {}
        self.lotes = {}
        self.lock = threading.RLock()

        # ultimos eventos para el dashboard (no se guardan en disco)
        self.eventos = deque(maxlen=40)

        # archivo donde se guarda la cola y los estados, para que si
        # el coordinador se cae no se pierda lo que estaba pendiente
        self.ruta_estado = Path(ruta_estado) if ruta_estado else None

        self.cargar_estado()

    # -------------------------------------------------
    # EVENTOS (para el dashboard)
    # -------------------------------------------------

    def registrar_evento(self, texto):

        with self.lock:
            hora = datetime.now().strftime("%H:%M:%S")
            self.eventos.append(f"{hora}  {texto}")

    def ultimos_eventos(self):

        with self.lock:
            return list(self.eventos)

    # -------------------------------------------------
    # GUARDAR Y CARGAR EL ESTADO EN DISCO
    # -------------------------------------------------

    def guardar_estado(self):

        if self.ruta_estado is None:
            return

        with self.lock:
            contenido = json.dumps(
                {"trabajos": self.trabajos, "lotes": self.lotes},
                ensure_ascii=False
            )

        # se escribe en un temporal y luego se renombra, asi nunca
        # queda un archivo a medias si se cae justo al guardar
        self.ruta_estado.parent.mkdir(parents=True, exist_ok=True)

        descriptor, temporal = tempfile.mkstemp(
            dir=self.ruta_estado.parent,
            prefix="estado_",
            suffix=".tmp"
        )

        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as archivo:
                archivo.write(contenido)
            os.replace(temporal, self.ruta_estado)
        except OSError:
            logging.exception("No se pudo guardar el estado del coordinador.")
            if os.path.exists(temporal):
                os.remove(temporal)

    def cargar_estado(self):

        if self.ruta_estado is None or not self.ruta_estado.exists():
            return

        try:
            datos = json.loads(self.ruta_estado.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logging.exception("No se pudo leer el estado guardado.")
            return

        self.trabajos = datos.get("trabajos", {})
        self.lotes = datos.get("lotes", {})

        # los que no habian empezado regresan a la cola, los que se
        # estaban ejecutando se quedan asi y el vigilante los reasigna
        # si su nodo ya no manda heartbeat
        en_cola = 0

        for job_id, trabajo in self.trabajos.items():
            trabajo.setdefault("hora_asignacion", 0.0)
            trabajo.setdefault("reasignaciones", 0)
            if trabajo["estado"] in ("PENDIENTE", "REASIGNADO"):
                self.cola.put(job_id)
                en_cola += 1

        logging.info(
            "Estado recuperado: %s trabajos, %s regresan a la cola.",
            len(self.trabajos),
            en_cola
        )

        self.registrar_evento(
            f"coordinador recuperado: {len(self.trabajos)} trabajos, "
            f"{en_cola} en cola"
        )

    # -------------------------------------------------
    # CREAR UN TRABAJO
    # -------------------------------------------------

    def crear_trabajo(
        self,
        tipo_modelo,
        configuracion,
        version_datos,
        semilla,
        lote_id=""
    ):

        # El job_id depende del contenido de los datos, no solo de la
        # etiqueta: si cambia el CSV, el trabajo es otro.
        version_datos = etiquetar_version(version_datos)

        contenido = {
            "tipo_modelo": tipo_modelo,
            "configuracion": configuracion,
            "version_datos": version_datos,
            "semilla": semilla
        }

        contenido_json = json.dumps(
            contenido,
            sort_keys=True,
            ensure_ascii=False
        )

        job_id = hashlib.sha256(
            contenido_json.encode("utf-8")
        ).hexdigest()

        with self.lock:

            # Evitar ejecutar dos veces el mismo trabajo.
            if job_id in self.trabajos:
                return job_id, True

            trabajo = {
                "job_id": job_id,
                "tipo_modelo": tipo_modelo,
                "configuracion": deepcopy(configuracion),
                "version_datos": version_datos,
                "semilla": semilla,
                "lote_id": lote_id,
                "estado": "PENDIENTE",
                "nodo_asignado": "",
                "token_asignacion": "",
                "version_asignacion": 0,
                "hora_asignacion": 0.0,
                "reasignaciones": 0,
                "metricas": {},
                "ruta_modelo": "",
                "mensaje_error": "",
                "progreso": 0.0,
                "epoca_actual": 0,
                "total_epocas": 0
            }

            self.trabajos[job_id] = trabajo

            self.cola.put(job_id)

            self.guardar_estado()

            return job_id, False

    # -------------------------------------------------
    # CREAR UN LOTE DE TRABAJOS
    # -------------------------------------------------

    def crear_lote(self, trabajos):

        lote_id = str(uuid.uuid4())
        job_ids = []

        with self.lock:

            self.lotes[lote_id] = {
                "lote_id": lote_id,
                "job_ids": []
            }

            for datos in trabajos:

                job_id, ya_existia = self.crear_trabajo(
                    tipo_modelo=datos["tipo_modelo"],
                    configuracion=datos["configuracion"],
                    version_datos=datos["version_datos"],
                    semilla=datos["semilla"],
                    lote_id=lote_id
                )

                job_ids.append(job_id)

                if job_id not in self.lotes[lote_id]["job_ids"]:
                    self.lotes[lote_id]["job_ids"].append(job_id)

            self.guardar_estado()

        return lote_id, job_ids

    # -------------------------------------------------
    # CONSULTAR UN TRABAJO
    # -------------------------------------------------

    def obtener_trabajo(self, job_id):

        with self.lock:

            trabajo = self.trabajos.get(job_id)

            if trabajo is None:
                return None

            return deepcopy(trabajo)

    # -------------------------------------------------
    # CONSULTAR UN LOTE
    # -------------------------------------------------

    def obtener_lote(self, lote_id):

        with self.lock:

            lote = self.lotes.get(lote_id)

            if lote is None:
                return None

            return deepcopy(lote)

    # -------------------------------------------------
    # OBTENER EL SIGUIENTE TRABAJO
    # -------------------------------------------------

    def obtener_siguiente_trabajo(self, node_id):

        with self.lock:

            while not self.cola.empty():

                try:
                    job_id = self.cola.get_nowait()
                except queue.Empty:
                    return None

                trabajo = self.trabajos.get(job_id)

                if trabajo is None:
                    continue

                if trabajo["estado"] not in (
                    "PENDIENTE",
                    "REASIGNADO"
                ):
                    continue

                trabajo["estado"] = "EJECUTANDO"
                trabajo["nodo_asignado"] = node_id
                trabajo["version_asignacion"] += 1
                trabajo["token_asignacion"] = str(uuid.uuid4())

                # se guarda cuando se asigno para checar el plazo
                trabajo["hora_asignacion"] = time.time()

                self.registrar_evento(
                    f"{trabajo['tipo_modelo']} {job_id[:8]} -> {node_id}"
                )

                self.guardar_estado()

                return deepcopy(trabajo)

            return None

    # -------------------------------------------------
    # ACTUALIZAR PROGRESO
    # -------------------------------------------------

    def actualizar_progreso(
        self,
        job_id,
        node_id,
        token,
        epoca,
        total_epocas,
        perdida,
        progreso
    ):

        with self.lock:

            trabajo = self.trabajos.get(job_id)

            if trabajo is None:
                return False

            # Verificar que el nodo conserve la asignación.
            if trabajo["estado"] != "EJECUTANDO":
                return False

            if trabajo["nodo_asignado"] != node_id:
                return False

            if trabajo["token_asignacion"] != token:
                return False

            trabajo["epoca_actual"] = epoca
            trabajo["total_epocas"] = total_epocas
            trabajo["progreso"] = progreso

            if perdida is not None:
                trabajo["metricas"]["perdida_actual"] = perdida

            return True

    # -------------------------------------------------
    # FINALIZAR UN TRABAJO
    # -------------------------------------------------

    def finalizar_trabajo(
        self,
        job_id,
        node_id,
        token,
        exitoso,
        metricas,
        ruta_modelo,
        mensaje_error
    ):

        with self.lock:

            trabajo = self.trabajos.get(job_id)

            if trabajo is None:
                return False, "El trabajo no existe."

            # Evitar resultados duplicados o de nodos reemplazados.
            if trabajo["estado"] != "EJECUTANDO":
                return False, "El trabajo ya no está en ejecución."

            if trabajo["nodo_asignado"] != node_id:
                return False, "El nodo ya no tiene asignado el trabajo."

            if trabajo["token_asignacion"] != token:
                return False, "El token de asignación no es válido."

            if exitoso:

                trabajo["estado"] = "TERMINADO"
                trabajo["metricas"] = deepcopy(metricas)
                trabajo["ruta_modelo"] = ruta_modelo
                trabajo["mensaje_error"] = ""
                trabajo["progreso"] = 1.0

                self.registrar_evento(f"terminado {job_id[:8]} en {node_id}")

                self.guardar_estado()

                return True, "Trabajo terminado correctamente."

            trabajo["estado"] = "FALLIDO"
            trabajo["mensaje_error"] = mensaje_error

            self.registrar_evento(f"fallo {job_id[:8]} en {node_id}")

            self.guardar_estado()

            return True, "El trabajo terminó con errores."

    # -------------------------------------------------
    # REASIGNAR UN TRABAJO
    # -------------------------------------------------

    def reasignar_trabajo(self, job_id, motivo):

        with self.lock:

            trabajo = self.trabajos.get(job_id)

            if trabajo is None:
                return False

            if trabajo["estado"] != "EJECUTANDO":
                return False

            trabajo["estado"] = "REASIGNADO"
            trabajo["nodo_asignado"] = ""
            trabajo["token_asignacion"] = ""
            trabajo["hora_asignacion"] = 0.0
            trabajo["reasignaciones"] = trabajo.get("reasignaciones", 0) + 1
            trabajo["mensaje_error"] = motivo

            self.cola.put(job_id)

            self.registrar_evento(f"reasignado {job_id[:8]}: {motivo}")

            self.guardar_estado()

            return True

    # -------------------------------------------------
    # LISTAR TRABAJOS
    # -------------------------------------------------

    def listar_trabajos(self):

        with self.lock:

            return [
                deepcopy(trabajo)
                for trabajo in self.trabajos.values()
            ]
