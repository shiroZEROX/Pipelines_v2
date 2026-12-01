
import os
import csv
import logging
import tempfile

from pathlib import Path

import numpy as np
from PIL import Image

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import (
    LidarPointCloud,
    RadarPointCloud
)
from nuscenes.utils.geometry_utils import (
    BoxVisibility,
    view_points,
    points_in_box
)


# =========================================================
# RUTAS DEL PROYECTO
# =========================================================

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_NUSCENES = (
    RAIZ_PROYECTO
    / "datos"
    / "nuscenes"
)

RUTA_PROCESADOS = (
    RAIZ_PROYECTO
    / "datos"
    / "procesados"
)

VERSION_NUSCENES = "v1.0-mini"

TAMANO_IMAGEN = 64


# =========================================================
# CONFIGURACIÓN
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [DATOS] %(levelname)s: %(message)s"
)

COLUMNAS_CSV = [
    "escena",
    "particion",
    "categoria",
    "distancia",
    "ancho",
    "largo",
    "alto",
    "visibilidad",
    "puntos_lidar",
    "puntos_radar",
    "velocidad"
]

CANALES_RADAR = [
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT"
]


# =========================================================
# CREAR DIRECTORIOS
# =========================================================

def crear_directorio():

    RUTA_PROCESADOS.mkdir(
        parents=True,
        exist_ok=True
    )


# =========================================================
# AGRUPAR CATEGORÍAS
# =========================================================

def agrupar_categoria(categoria):

    if categoria.startswith("vehicle."):

        return "vehiculo"

    if categoria.startswith("human.pedestrian."):

        return "peaton"

    return "otros"


# =========================================================
# CREAR PARTICIONES POR ESCENA
# =========================================================

def crear_particiones(escenas):

    escenas_ordenadas = sorted(
        escenas,
        key=lambda escena: escena["name"]
    )

    total = len(escenas_ordenadas)

    cantidad_entrenamiento = int(total * 0.6)
    cantidad_validacion = int(total * 0.2)

    particiones = {}

    for indice, escena in enumerate(escenas_ordenadas):

        if indice < cantidad_entrenamiento:

            particion = "entrenamiento"

        elif indice < cantidad_entrenamiento + cantidad_validacion:

            particion = "validacion"

        else:

            particion = "prueba"

        particiones[escena["token"]] = particion

    return particiones


# =========================================================
# CALCULAR DISTANCIA DEL OBJETO
# =========================================================

def calcular_distancia(centro_objeto, posicion_vehiculo):

    centro_objeto = np.asarray(
        centro_objeto,
        dtype=np.float64
    )

    posicion_vehiculo = np.asarray(
        posicion_vehiculo,
        dtype=np.float64
    )

    diferencia = (
        centro_objeto[:2] - posicion_vehiculo[:2]
    )

    return float(np.linalg.norm(diferencia))


# =========================================================
# CONTAR PUNTOS DENTRO DE UNA CAJA
# =========================================================

def contar_puntos(caja, puntos):

    if puntos is None or puntos.size == 0:

        return 0

    coordenadas = puntos[:3, :]

    dentro = points_in_box(
        caja,
        coordenadas
    )

    return int(
        np.count_nonzero(dentro)
    )


# =========================================================
# OBTENER PUNTOS LIDAR
# =========================================================

def obtener_puntos_lidar(nusc, token_lidar):

    ruta_lidar, cajas, _ = nusc.get_sample_data(
        token_lidar,
        box_vis_level=BoxVisibility.NONE
    )

    nube = LidarPointCloud.from_file(
        ruta_lidar
    )

    puntos = nube.points

    conteos = {}

    for caja in cajas:

        conteos[caja.token] = contar_puntos(
            caja,
            puntos
        )

    return conteos


# =========================================================
# OBTENER PUNTOS RADAR
# =========================================================

def obtener_puntos_radar(nusc, datos_sample):

    conteos = {}

    for canal in CANALES_RADAR:

        if canal not in datos_sample:

            continue

        token_radar = datos_sample[canal]

        ruta_radar, cajas, _ = nusc.get_sample_data(
            token_radar,
            box_vis_level=BoxVisibility.NONE
        )

        nube = RadarPointCloud.from_file(
            ruta_radar
        )

        puntos = nube.points

        for caja in cajas:

            cantidad = contar_puntos(
                caja,
                puntos
            )

            conteos[caja.token] = (
                conteos.get(caja.token, 0) + cantidad
            )

    return conteos


# =========================================================
# OBTENER VELOCIDAD DEL OBJETO
# =========================================================

def obtener_velocidad(nusc, token_anotacion):

    velocidad = nusc.box_velocity(
        token_anotacion
    )

    if velocidad is None:

        return 0.0

    velocidad = np.asarray(
        velocidad,
        dtype=np.float64
    )

    if not np.all(np.isfinite(velocidad)):

        return 0.0

    return float(
        np.linalg.norm(velocidad)
    )


# =========================================================
# OBTENER VISIBILIDAD
# =========================================================

def obtener_visibilidad(nusc, token_visibilidad):

    try:

        registro = nusc.get(
            "visibility",
            token_visibilidad
        )

        # "level" es texto ("v0-40", "v40-60", ...): int() fallaba y la
        # visibilidad salia siempre 0. El token del nivel es el numero
        # 1 (0-40 %) a 4 (80-100 %), segun visibility.json.
        return int(registro["token"])

    except (KeyError, ValueError, TypeError):

        return 0


# =========================================================
# EXTRAER RECORTE DE IMAGEN
# =========================================================

def extraer_recorte(
    nusc,
    token_camara,
    token_anotacion
):

    ruta_imagen, cajas, calibracion = nusc.get_sample_data(
        token_camara,
        box_vis_level=BoxVisibility.NONE
    )

    caja_objeto = None

    for caja in cajas:

        if caja.token == token_anotacion:

            caja_objeto = caja
            break

    if caja_objeto is None:

        return None

    esquinas = caja_objeto.corners()

    # Conservar únicamente las esquinas delante de la cámara.

    esquinas_delante = esquinas[2, :] > 0.1

    if not np.any(esquinas_delante):

        return None

    puntos_proyectados = view_points(
        esquinas[:, esquinas_delante],
        calibracion,
        normalize=True
    )

    with Image.open(ruta_imagen) as imagen_original:

        imagen = imagen_original.convert("RGB")

        ancho_imagen, alto_imagen = imagen.size

        x_min = max(
            0,
            int(np.floor(np.min(puntos_proyectados[0, :])))
        )

        y_min = max(
            0,
            int(np.floor(np.min(puntos_proyectados[1, :])))
        )

        x_max = min(
            ancho_imagen,
            int(np.ceil(np.max(puntos_proyectados[0, :])))
        )

        y_max = min(
            alto_imagen,
            int(np.ceil(np.max(puntos_proyectados[1, :])))
        )

        if x_max <= x_min or y_max <= y_min:

            return None

        recorte = imagen.crop(
            (x_min, y_min, x_max, y_max)
        )

        recorte = recorte.resize(
            (TAMANO_IMAGEN, TAMANO_IMAGEN),
            Image.Resampling.BILINEAR
        )

        return np.asarray(
            recorte,
            dtype=np.uint8
        )


# =========================================================
# GUARDAR ARCHIVO CSV
# =========================================================

def guardar_csv(registros):

    ruta_destino = (
        RUTA_PROCESADOS
        / "objetos.csv"
    )

    descriptor, ruta_temporal = tempfile.mkstemp(
        prefix="objetos_temporal_",
        suffix=".csv",
        dir=RUTA_PROCESADOS
    )

    try:

        with os.fdopen(
            descriptor,
            "w",
            newline="",
            encoding="utf-8"
        ) as archivo:

            escritor = csv.DictWriter(
                archivo,
                fieldnames=COLUMNAS_CSV
            )

            escritor.writeheader()

            escritor.writerows(registros)

        os.replace(
            ruta_temporal,
            ruta_destino
        )

    except Exception:

        if os.path.exists(ruta_temporal):

            os.remove(ruta_temporal)

        raise

    logging.info(
        "Archivo generado: %s",
        ruta_destino
    )


# =========================================================
# GUARDAR ARCHIVO NPY
# =========================================================

def guardar_npy(imagenes, categorias, particiones):

    ruta_destino = (
        RUTA_PROCESADOS
        / "recortes.npy"
    )

    contenido = {
        "imagenes": np.asarray(
            imagenes,
            dtype=np.uint8
        ),
        "categorias": np.asarray(
            categorias,
            dtype=str
        ),
        "particion": np.asarray(
            particiones,
            dtype=str
        )
    }

    descriptor, ruta_temporal = tempfile.mkstemp(
        prefix="recortes_temporal_",
        suffix=".npy",
        dir=RUTA_PROCESADOS
    )

    try:

        with os.fdopen(descriptor, "wb") as archivo:

            np.save(
                archivo,
                contenido,
                allow_pickle=True
            )

        os.replace(
            ruta_temporal,
            ruta_destino
        )

    except Exception:

        if os.path.exists(ruta_temporal):

            os.remove(ruta_temporal)

        raise

    logging.info(
        "Archivo generado: %s",
        ruta_destino
    )


# =========================================================
# VALIDAR DATOS GENERADOS
# =========================================================

def validar_resultados(registros, imagenes, categorias, particiones):

    if not registros:

        raise ValueError(
            "No se generaron registros para objetos.csv."
        )

    if not imagenes:

        raise ValueError(
            "No se generaron recortes para recortes.npy."
        )

    if not (
        len(imagenes) == len(categorias) == len(particiones)
    ):

        raise ValueError(
            "Las imágenes, categorías y particiones "
            "no tienen la misma cantidad de elementos."
        )

    particiones_validas = {
        "entrenamiento",
        "validacion",
        "prueba"
    }

    particiones_csv = {
        registro["particion"]
        for registro in registros
    }

    particiones_npy = set(particiones)

    if not particiones_validas.issubset(particiones_csv):

        raise ValueError(
            "Faltan particiones en objetos.csv."
        )

    if not particiones_validas.issubset(particiones_npy):

        raise ValueError(
            "Faltan particiones en recortes.npy."
        )

    categorias_entrenamiento = {
        categoria
        for categoria, particion in zip(
            categorias,
            particiones
        )
        if particion == "entrenamiento"
    }

    categorias_totales = set(categorias)

    if categorias_entrenamiento != categorias_totales:

        logging.warning(
            "Hay categorías de imágenes que no aparecen "
            "en la partición de entrenamiento: %s",
            sorted(categorias_totales - categorias_entrenamiento)
        )

    logging.info(
        "Validación de archivos completada."
    )

    logging.info(
        "Registros CSV: %s",
        len(registros)
    )

    logging.info(
        "Recortes NPY: %s",
        len(imagenes)
    )


# =========================================================
# PREPARAR NUSCENES
# =========================================================

def preparar_nuscenes():

    logging.info(
        "Iniciando preparación de nuScenes mini."
    )

    crear_directorio()

    if not RUTA_NUSCENES.exists():

        raise FileNotFoundError(
            f"No se encontró la carpeta nuScenes: {RUTA_NUSCENES}"
        )

    nusc = NuScenes(
        version=VERSION_NUSCENES,
        dataroot=str(RUTA_NUSCENES),
        verbose=True
    )

    escenas = nusc.scene

    logging.info(
        "Escenas cargadas: %s",
        len(escenas)
    )

    particiones_escenas = crear_particiones(
        escenas
    )

    logging.info(
        "Particiones asignadas por escena."
    )

    registros = []

    imagenes = []
    categorias = []
    particiones = []

    # =====================================================
    # RECORRER ESCENAS
    # =====================================================

    for escena in escenas:

        token_escena = escena["token"]

        nombre_escena = escena["name"]

        particion = particiones_escenas[
            token_escena
        ]

        logging.info(
            "Procesando escena %s (%s).",
            nombre_escena,
            particion
        )

        token_sample = escena["first_sample_token"]

        # =================================================
        # RECORRER MUESTRAS DE LA ESCENA
        # =================================================

        while token_sample:

            sample = nusc.get(
                "sample",
                token_sample
            )

            datos_sample = sample["data"]

            token_lidar = datos_sample["LIDAR_TOP"]

            token_camara = datos_sample.get("CAM_FRONT")

            # =============================================
            # OBTENER NUBE LIDAR
            # =============================================

            puntos_lidar = obtener_puntos_lidar(
                nusc,
                token_lidar
            )

            # =============================================
            # OBTENER PUNTOS RADAR
            # =============================================

            puntos_radar = obtener_puntos_radar(
                nusc,
                datos_sample
            )

            # =============================================
            # POSICIÓN DEL VEHÍCULO
            # =============================================

            registro_lidar = nusc.get(
                "sample_data",
                token_lidar
            )

            ego_pose = nusc.get(
                "ego_pose",
                registro_lidar["ego_pose_token"]
            )

            posicion_vehiculo = ego_pose["translation"]

            # =============================================
            # RECORRER ANOTACIONES
            # =============================================

            for token_anotacion in sample["anns"]:

                anotacion = nusc.get(
                    "sample_annotation",
                    token_anotacion
                )

                instancia = nusc.get(
                    "instance",
                    anotacion["instance_token"]
                )

                categoria_original = nusc.get(
                    "category",
                    instancia["category_token"]
                )["name"]

                categoria = agrupar_categoria(
                    categoria_original
                )

                ancho, largo, alto = anotacion["size"]

                distancia = calcular_distancia(
                    anotacion["translation"],
                    posicion_vehiculo
                )

                visibilidad = obtener_visibilidad(
                    nusc,
                    anotacion["visibility_token"]
                )

                cantidad_lidar = puntos_lidar.get(
                    token_anotacion,
                    0
                )

                cantidad_radar = puntos_radar.get(
                    token_anotacion,
                    0
                )

                velocidad = obtener_velocidad(
                    nusc,
                    token_anotacion
                )

                # =========================================
                # GUARDAR REGISTRO DEL OBJETO
                # =========================================

                registro = {
                    "escena": nombre_escena,
                    "particion": particion,
                    "categoria": categoria,
                    "distancia": distancia,
                    "ancho": float(ancho),
                    "largo": float(largo),
                    "alto": float(alto),
                    "visibilidad": visibilidad,
                    "puntos_lidar": cantidad_lidar,
                    "puntos_radar": cantidad_radar,
                    "velocidad": velocidad
                }

                registros.append(
                    registro
                )

                # =========================================
                # EXTRAER RECORTE DE CÁMARA
                # =========================================

                if token_camara is not None:

                    recorte = extraer_recorte(
                        nusc,
                        token_camara,
                        token_anotacion
                    )

                    if recorte is not None:

                        imagenes.append(
                            recorte
                        )

                        categorias.append(
                            categoria
                        )

                        particiones.append(
                            particion
                        )

            # =============================================
            # SIGUIENTE MUESTRA
            # =============================================

            token_sample = sample["next"]

    # =====================================================
    # VALIDAR RESULTADOS
    # =====================================================

    logging.info(
        "Finalizó el procesamiento de escenas."
    )

    validar_resultados(
        registros,
        imagenes,
        categorias,
        particiones
    )

    # =====================================================
    # GUARDAR ARCHIVOS
    # =====================================================

    guardar_csv(
        registros
    )

    guardar_npy(
        imagenes,
        categorias,
        particiones
    )

    logging.info(
        "Preparación de nuScenes finalizada correctamente."
    )


# =========================================================
# EJECUCIÓN PRINCIPAL
# =========================================================

if __name__ == "__main__":

    try:

        preparar_nuscenes()

    except Exception:

        logging.exception(
            "Error durante la preparación de nuScenes."
        )

        raise