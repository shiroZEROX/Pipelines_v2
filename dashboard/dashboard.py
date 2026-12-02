"""
Dashboard en tiempo real.

Corre en su propio contenedor. Se conecta al coordinador con el
stream ObservarSistema y guarda la ultima foto que le llega. La pagina
le pregunta esa foto cada segundo, asi se actualiza sola sin recargar.

Si el dashboard se cae o le llegan muchas visitas, el coordinador
ni se entera: las visitas solo leen la foto guardada aqui, nunca
llegan al coordinador.
"""

import json
import logging
import os
import sys
import threading
import time

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import grpc

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import entrenamiento_pb2 as pb2
import entrenamiento_pb2_grpc as pb2_grpc

COORDINADOR = os.environ.get("SERVIDOR_COORDINADOR", "servidor:50051")
PUERTO_WEB = int(os.environ.get("PUERTO_DASHBOARD", "8080"))
PAGINA = Path(__file__).resolve().parent / "index.html"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [DASHBOARD] %(levelname)s: %(message)s"
)

# ultima foto que mando el coordinador
ultima = {"conectado": False, "foto": None}
lock = threading.Lock()


def escuchar_coordinador():

    espera = 1

    while True:

        try:
            canal = grpc.insecure_channel(COORDINADOR)
            stub = pb2_grpc.ServicioEntrenamientoStub(canal)

            flujo = stub.ObservarSistema(
                pb2.SolicitudObservar(intervalo_ms=1000)
            )

            for mensaje in flujo:

                with lock:
                    ultima["conectado"] = True
                    ultima["foto"] = json.loads(mensaje.foto_json)

                espera = 1

        except grpc.RpcError as error:

            logging.warning(
                "Sin conexion con el coordinador (%s), reintentando",
                error.code().name
            )

        with lock:
            ultima["conectado"] = False

        # si se cae el coordinador se reintenta con backoff
        time.sleep(espera)
        espera = min(espera * 2, 10)


class Manejador(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path == "/api/estado":

            with lock:
                cuerpo = json.dumps(ultima).encode("utf-8")

            tipo = "application/json"

        elif self.path in ("/", "/index.html"):

            cuerpo = PAGINA.read_bytes()
            tipo = "text/html; charset=utf-8"

        else:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def log_message(self, formato, *args):
        # para que no llene el log con cada consulta de la pagina
        pass


if __name__ == "__main__":

    threading.Thread(
        target=escuchar_coordinador,
        name="stream-coordinador",
        daemon=True
    ).start()

    logging.info("Dashboard en el puerto %s", PUERTO_WEB)

    ThreadingHTTPServer(("0.0.0.0", PUERTO_WEB), Manejador).serve_forever()
