import os
import sys
import json

from pathlib import Path

import grpc
from google.protobuf.message_factory import GetMessageClass

# Ruta principal del proyecto
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_PROYECTO))

import entrenamiento_pb2 as pb2
import entrenamiento_pb2_grpc as pb2_grpc

from servidor_cliente.planificador import (
    GRID_REGRESION_LINEAL,
    GRID_MLP,
    GRID_CNN,
    BASE_REFERENCIA
)


# Dirección del coordinador --> modificar para usar en otra pc colocar la ip de la pc donde se ejecuta el servidor
SERVIDOR = os.environ.get(
    "SERVIDOR_COORDINADOR",
    "servidor:50051"
)


def crear_solicitud(nombre_metodo, valores):

    servicio = pb2.DESCRIPTOR.services_by_name[
        "ServicioEntrenamiento"
    ]

    metodo = servicio.methods_by_name[nombre_metodo]

    clase_mensaje = GetMessageClass(metodo.input_type)

    solicitud = clase_mensaje()

    for campo, valor in valores.items():
        setattr(solicitud, campo, valor)

    return solicitud


def mostrar_trabajo(trabajo):

    print("\n----- ESTADO DEL TRABAJO -----")
    print("ID:", trabajo.job_id)
    print("Estado:", trabajo.estado)
    print("Modelo:", trabajo.tipo_modelo)
    print("Nodo:", trabajo.nodo_asignado)
    print("Progreso:", f"{trabajo.progreso * 100:.1f}%")

    if trabajo.total_epocas:
        print(
            "Épocas:",
            f"{trabajo.epoca_actual}/{trabajo.total_epocas}"
        )

    if trabajo.metricas_json:
        print("Métricas:", trabajo.metricas_json)

    if trabajo.ruta_modelo:
        print("Modelo guardado:", trabajo.ruta_modelo)

    if trabajo.mensaje_error:
        print("Error:", trabajo.mensaje_error)


def enviar_entrenamiento(stub):

    print("\nMODELOS DISPONIBLES")
    print("1. Regresión lineal")
    print("2. MLP")
    print("3. CNN")

    tipo = int(input("Selecciona el modelo: "))

    if tipo not in (1, 2, 3):
        print("Modelo no válido.")
        return

    configuracion = input(
        "Configuración en JSON ({} si no necesitas opciones): "
    )

    if not configuracion.strip():
        configuracion = "{}"

    json.loads(configuracion)

    version_datos = input("Versión de los datos: ")
    semilla = int(input("Semilla: "))

    solicitud = crear_solicitud(
        "EnviarEntrenamiento",
        {
            "tipo_modelo": tipo,
            "configuracion_json": configuracion,
            "version_datos": version_datos,
            "semilla": semilla
        }
    )

    respuesta = stub.EnviarEntrenamiento(solicitud)

    print("\nTrabajo enviado correctamente.")
    print("ID:", respuesta.job_id)
    print("Estado:", respuesta.estado)
    print("Mensaje:", respuesta.mensaje)

    if respuesta.ya_existia:
        print("Este trabajo ya había sido registrado.")


def enviar_grid_search(stub):

    print("\nGRID SEARCH")
    print("1. Regresión lineal")
    print("2. MLP")
    print("3. CNN")

    tipo = int(input("Selecciona el modelo: "))

    grids = {
        1: GRID_REGRESION_LINEAL,
        2: GRID_MLP,
        3: GRID_CNN
    }

    if tipo not in grids:
        print("Modelo no válido.")
        return

    espacio = grids[tipo]

    base = BASE_REFERENCIA[
        ["REGRESION_LINEAL", "MLP", "CNN"][tipo - 1]
    ]

    version_datos = input("Versión de los datos: ")
    semilla = int(input("Semilla: "))

    solicitud = crear_solicitud(
        "EnviarGridSearch",
        {
            "tipo_modelo": tipo,
            "espacio_busqueda_json": json.dumps(espacio),
            "configuracion_base_json": json.dumps(base),
            "version_datos": version_datos,
            "semilla": semilla
        }
    )

    respuesta = stub.EnviarGridSearch(solicitud)

    print("\nGrid Search enviado correctamente.")
    print("ID del lote:", respuesta.lote_id)
    print("Total de trabajos:", respuesta.total_trabajos)

    print("\nTrabajos generados:")

    for job_id in respuesta.job_ids:
        print(job_id)


def consultar_trabajo(stub):

    job_id = input("Introduce el ID del trabajo: ")

    solicitud = crear_solicitud(
        "ConsultarTrabajo",
        {
            "job_id": job_id
        }
    )

    trabajo = stub.ConsultarTrabajo(solicitud)

    mostrar_trabajo(trabajo)


def consultar_lote(stub):

    lote_id = input("Introduce el ID del lote: ")

    solicitud = crear_solicitud(
        "ConsultarLote",
        {
            "lote_id": lote_id
        }
    )

    respuesta = stub.ConsultarLote(solicitud)

    print("\n----- RESULTADOS DEL LOTE -----")
    print("ID del lote:", respuesta.lote_id)
    print("Trabajos:", len(respuesta.trabajos))
    print("Completo:", respuesta.completo)

    for trabajo in respuesta.trabajos:
        mostrar_trabajo(trabajo)

    if respuesta.mejor_job_id:
        print("\n----- MEJOR CONFIGURACIÓN -----")
        print("Trabajo:", respuesta.mejor_job_id)
        print("Configuración:", respuesta.mejor_configuracion_json)
        print("Métricas:", respuesta.mejores_metricas_json)


def menu():

    canal = grpc.insecure_channel(SERVIDOR)

    try:

        print("Conectando con el coordinador...")
        print("Dirección:", SERVIDOR)

        grpc.channel_ready_future(canal).result(
            timeout=10
        )

        print("Conexión establecida.")

        stub = pb2_grpc.ServicioEntrenamientoStub(canal)

        while True:

            print("\n===== CLIENTE DE ENTRENAMIENTO =====")
            print("1. Enviar entrenamiento")
            print("2. Ejecutar Grid Search")
            print("3. Consultar trabajo")
            print("4. Consultar lote")
            print("5. Salir")

            opcion = input("Selecciona una opción: ")

            try:

                if opcion == "1":
                    enviar_entrenamiento(stub)

                elif opcion == "2":
                    enviar_grid_search(stub)

                elif opcion == "3":
                    consultar_trabajo(stub)

                elif opcion == "4":
                    consultar_lote(stub)

                elif opcion == "5":
                    break

                else:
                    print("Opción no válida.")

            except grpc.RpcError as error:
                print("\nError de comunicación:")
                print(error.code())
                print(error.details())

            except (ValueError, json.JSONDecodeError) as error:
                print("\nDato incorrecto:", error)

    except grpc.FutureTimeoutError:
        print("No fue posible conectar con el coordinador.")
        print("Verifica que el servidor esté activo en:", SERVIDOR)

    finally:
        canal.close()


if __name__ == "__main__":
    menu()