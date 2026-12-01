
import os
import json
import hashlib
import logging
import tempfile
import time

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge, Lasso, RidgeCV, ElasticNetCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =========================================================
# RUTAS DEL PROYECTO
# =========================================================

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_DATOS = (
    RAIZ_PROYECTO
    / "datos"
    / "procesados"
    / "objetos.csv"
)

RUTA_MODELOS = (
    RAIZ_PROYECTO
    / "resultados"
    / "modelos"
)


# =========================================================
# CONFIGURACIÓN
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [REGRESION] %(levelname)s: %(message)s"
)


# Nombres de columnas esperados en objetos.csv.
# Pueden modificarse mediante la configuración del trabajo.

COLUMNAS_PREDETERMINADAS = {
    "escena": "escena",
    "particion": "particion",
    "categoria": "categoria",
    "distancia": "distancia",
    "ancho": "ancho",
    "largo": "largo",
    "alto": "alto",
    "visibilidad": "visibilidad",
    "objetivo": "puntos_lidar"
}


COLUMNAS_NUMERICAS = [
    "distancia",
    "ancho",
    "largo",
    "alto",
    "visibilidad"
]

COLUMNA_CATEGORICA = "categoria"

COLUMNA_OBJETIVO = "puntos_lidar"


# =========================================================
# PREPARAR COLUMNAS
# =========================================================

def obtener_columnas(configuracion):

    columnas = dict(COLUMNAS_PREDETERMINADAS)

    personalizadas = configuracion.get(
        "columnas",
        {}
    )

    if not isinstance(personalizadas, dict):

        raise ValueError(
            "La configuración 'columnas' debe ser un diccionario."
        )

    columnas.update(personalizadas)

    return columnas


# =========================================================
# CARGAR DATOS
# =========================================================

def cargar_datos(ruta_datos):

    if not ruta_datos.exists():

        raise FileNotFoundError(
            f"No se encontró el archivo de datos: {ruta_datos}"
        )

    datos = pd.read_csv(ruta_datos)

    if datos.empty:

        raise ValueError(
            "El archivo objetos.csv está vacío."
        )

    return datos


# =========================================================
# VALIDAR ESTRUCTURA DE LOS DATOS
# =========================================================

def validar_columnas(datos, columnas):

    requeridas = [
        columnas["particion"],
        columnas["categoria"],
        columnas["distancia"],
        columnas["ancho"],
        columnas["largo"],
        columnas["alto"],
        columnas["visibilidad"],
        columnas["objetivo"]
    ]

    faltantes = [
        columna
        for columna in requeridas
        if columna not in datos.columns
    ]

    if faltantes:

        raise ValueError(
            "Faltan columnas en objetos.csv: "
            + ", ".join(faltantes)
        )

    particion = columnas["particion"]

    valores_validos = {
        "entrenamiento",
        "validacion",
        "prueba"
    }

    valores_existentes = {
        str(valor).strip().lower()
        for valor in datos[particion].dropna().unique()
    }

    faltan_particiones = valores_validos - valores_existentes

    if faltan_particiones:

        raise ValueError(
            "Faltan particiones en objetos.csv: "
            + ", ".join(sorted(faltan_particiones))
        )


# =========================================================
# SEPARAR ENTRENAMIENTO, VALIDACIÓN Y PRUEBA
# =========================================================

def separar_datos(datos, columnas):

    columna_particion = columnas["particion"]

    etiquetas = (
        datos[columna_particion]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    entrenamiento = datos[
        etiquetas == "entrenamiento"
    ].copy()

    validacion = datos[
        etiquetas == "validacion"
    ].copy()

    prueba = datos[
        etiquetas == "prueba"
    ].copy()

    if entrenamiento.empty or validacion.empty or prueba.empty:

        raise ValueError(
            "Las tres particiones deben contener registros."
        )

    return entrenamiento, validacion, prueba


# =========================================================
# CONSTRUIR VARIABLES DE ENTRADA
# =========================================================

def preparar_variables(datos, columnas):

    nombres_numericos = [
        columnas["distancia"],
        columnas["ancho"],
        columnas["largo"],
        columnas["alto"],
        columnas["visibilidad"]
    ]

    nombre_categoria = columnas["categoria"]

    nombre_objetivo = columnas["objetivo"]

    caracteristicas = datos[
        nombres_numericos + [nombre_categoria]
    ].copy()

    objetivo = pd.to_numeric(
        datos[nombre_objetivo],
        errors="coerce"
    )

    for columna in nombres_numericos:

        caracteristicas[columna] = pd.to_numeric(
            caracteristicas[columna],
            errors="coerce"
        )

    caracteristicas[nombre_categoria] = (
        caracteristicas[nombre_categoria]
        .fillna("desconocida")
        .astype(str)
    )

    # Eliminar registros sin variable objetivo válida.

    mascara = objetivo.notna()

    caracteristicas = caracteristicas.loc[
        mascara
    ].copy()

    objetivo = objetivo.loc[
        mascara
    ].astype(float)

    if caracteristicas.empty:

        raise ValueError(
            "No existen registros válidos para entrenar."
        )

    return caracteristicas, objetivo


# =========================================================
# CARACTERÍSTICAS GEOMÉTRICAS
# =========================================================

class CaracteristicasGeometricas(BaseEstimator, TransformerMixin):
    """
    Recibe [distancia, ancho, largo, alto, visibilidad] y devuelve
    variables con la forma física del problema: los puntos LiDAR que
    recibe un objeto crecen con su superficie y caen con el cuadrado
    de la distancia, y la oclusión los reduce. Una recta sobre las
    medidas crudas no puede representar esa relación.
    """

    NOMBRES = [
        "log_distancia", "inv_distancia", "inv_distancia2",
        "log_area", "log_volumen", "log_ancho", "log_largo", "log_alto",
        "area_d2", "volumen_d2", "frente_d2",
        "visibilidad", "vis_1", "vis_2", "vis_3",
        "vis_area_d2", "vis_inv_d2"
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        distancia = np.maximum(X[:, 0], 1.0)
        ancho = np.maximum(X[:, 1], 1e-3)
        largo = np.maximum(X[:, 2], 1e-3)
        alto = np.maximum(X[:, 3], 1e-3)
        visibilidad = X[:, 4]

        area = ancho * largo
        volumen = area * alto
        d2 = distancia ** 2

        return np.column_stack([
            np.log(distancia), 1 / distancia, 1 / d2,
            np.log(area), np.log(volumen),
            np.log(ancho), np.log(largo), np.log(alto),
            area / d2, volumen / d2, ancho * alto / d2,
            visibilidad,
            visibilidad == 1, visibilidad == 2, visibilidad == 3,
            visibilidad * area / d2 / 4,
            visibilidad / d2 / 4
        ]).astype(float)


ALGORITMOS = ("ridge", "lasso", "ridgecv", "elasticnet")

CARACTERISTICAS = ("basicas", "geometricas")


# =========================================================
# CREAR PIPELINE DE PREPROCESAMIENTO Y MODELO
# =========================================================

def crear_modelo(configuracion, validacion_cruzada=5):

    algoritmo = str(
        configuracion.get(
            "algoritmo",
            "ridge"
        )
    ).lower()

    alpha = float(
        configuracion.get(
            "alpha",
            1.0
        )
    )

    normalizar = bool(
        configuracion.get(
            "normalizar",
            True
        )
    )

    if alpha <= 0:

        raise ValueError(
            "El valor de alpha debe ser mayor que cero."
        )

    caracteristicas = str(
        configuracion.get(
            "caracteristicas",
            "basicas"
        )
    ).lower()

    if caracteristicas not in CARACTERISTICAS:

        raise ValueError(
            "Características no soportadas. Utilice: "
            + ", ".join(CARACTERISTICAS)
        )

    if algoritmo == "ridgecv":

        # alpha se elige por validación cruzada sobre entrenamiento.
        modelo = RidgeCV(
            alphas=np.logspace(-3, 3, 25),
            cv=validacion_cruzada
        )

    elif algoritmo == "elasticnet":

        modelo = ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9, 1.0],
            alphas=np.logspace(-4, 1, 30),
            cv=validacion_cruzada,
            max_iter=20000,
            random_state=42
        )

    elif algoritmo == "ridge":

        modelo = Ridge(
            alpha=alpha
        )

    elif algoritmo == "lasso":

        modelo = Lasso(
            alpha=alpha,
            max_iter=10000,
            random_state=42
        )

    else:

        raise ValueError(
            "Algoritmo no soportado. Utilice: "
            + ", ".join(ALGORITMOS)
        )

    columnas_numericas = COLUMNAS_NUMERICAS

    transformaciones_numericas = [
        (
            "imputador",
            SimpleImputer(strategy="median")
        )
    ]

    if caracteristicas == "geometricas":

        transformaciones_numericas.append(
            (
                "geometricas",
                CaracteristicasGeometricas()
            )
        )

    if normalizar:

        transformaciones_numericas.append(
            (
                "escalador",
                StandardScaler()
            )
        )

    preprocesador_numerico = Pipeline(
        steps=transformaciones_numericas
    )

    preprocesador_categorico = Pipeline(
        steps=[
            (
                "imputador",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),

            (
                "codificador",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocesador = ColumnTransformer(
        transformers=[

            (
                "numericas",
                preprocesador_numerico,
                columnas_numericas
            ),

            (
                "categoria",
                preprocesador_categorico,
                [COLUMNA_CATEGORICA]
            )
        ]
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocesamiento",
                preprocesador
            ),

            (
                "modelo",
                modelo
            )
        ]
    )

    return pipeline


# =========================================================
# CALCULAR MÉTRICAS
# =========================================================

def calcular_metricas(valores_reales, predicciones):

    rmse = float(
        np.sqrt(
            mean_squared_error(
                valores_reales,
                predicciones
            )
        )
    )

    r2 = float(
        r2_score(
            valores_reales,
            predicciones
        )
    )

    mae = float(
        mean_absolute_error(
            valores_reales,
            predicciones
        )
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }


# =========================================================
# GENERAR IDENTIFICADOR DEL MODELO
# =========================================================

def generar_identificador(
    configuracion,
    version_datos,
    semilla
):

    contenido = {
        "modelo": "REGRESION_LINEAL",
        "configuracion": configuracion,
        "version_datos": version_datos,
        "semilla": semilla
    }

    texto = json.dumps(
        contenido,
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        texto.encode("utf-8")
    ).hexdigest()


# =========================================================
# GUARDAR MODELO DE FORMA ATÓMICA
# =========================================================

def guardar_modelo_atomico(modelo, ruta_destino):

    ruta_destino.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    descriptor, ruta_temporal = tempfile.mkstemp(
        prefix="modelo_temporal_",
        suffix=".joblib",
        dir=ruta_destino.parent
    )

    os.close(descriptor)

    try:

        joblib.dump(
            modelo,
            ruta_temporal
        )

        # El archivo definitivo aparece completo
        # mediante un reemplazo atómico.

        os.replace(
            ruta_temporal,
            ruta_destino
        )

    except Exception:

        if os.path.exists(ruta_temporal):
            os.remove(ruta_temporal)

        raise


# =========================================================
# ENTRENAR REGRESIÓN LINEAL
# =========================================================

def entrenar_regresion(
    configuracion,
    version_datos,
    semilla,
    callback_progreso=None,
    callback_historial=None
):

    logging.info(
        "Iniciando entrenamiento de regresión lineal."
    )

    # -----------------------------------------------------
    # 1. CONFIGURAR COLUMNAS
    # -----------------------------------------------------

    columnas = obtener_columnas(
        configuracion
    )

    global COLUMNAS_NUMERICAS
    global COLUMNA_CATEGORICA

    COLUMNAS_NUMERICAS = [
        columnas["distancia"],
        columnas["ancho"],
        columnas["largo"],
        columnas["alto"],
        columnas["visibilidad"]
    ]

    COLUMNA_CATEGORICA = columnas["categoria"]

    # -----------------------------------------------------
    # 2. CARGAR DATOS
    # -----------------------------------------------------

    datos = cargar_datos(
        RUTA_DATOS
    )

    validar_columnas(
        datos,
        columnas
    )

    # -----------------------------------------------------
    # 3. SEPARAR PARTICIONES
    # -----------------------------------------------------

    entrenamiento, validacion, prueba = separar_datos(
        datos,
        columnas
    )

    X_train, y_train = preparar_variables(
        entrenamiento,
        columnas
    )

    X_val, y_val = preparar_variables(
        validacion,
        columnas
    )

    X_test, y_test = preparar_variables(
        prueba,
        columnas
    )

    logging.info(
        "Registros: entrenamiento=%s, validación=%s, prueba=%s",
        len(X_train),
        len(X_val),
        len(X_test)
    )

    # -----------------------------------------------------
    # 4. NOTIFICAR INICIO
    # -----------------------------------------------------

    if callback_progreso:

        callback_progreso(
            0,
            1,
            0.0,
            0.0
        )

    # -----------------------------------------------------
    # 5. CREAR Y ENTRENAR MODELO
    # -----------------------------------------------------

    # La validación cruzada de RidgeCV/ElasticNetCV usa solo
    # entrenamiento y agrupa por escena para no filtrar escenas.
    validacion_cruzada = 5

    if columnas["escena"] in entrenamiento.columns:

        grupos = entrenamiento.loc[
            X_train.index,
            columnas["escena"]
        ]

        if grupos.nunique() >= 2:

            validacion_cruzada = list(
                GroupKFold(
                    n_splits=min(5, grupos.nunique())
                ).split(X_train, y_train, grupos)
            )

    modelo = crear_modelo(
        configuracion,
        validacion_cruzada
    )

    inicio_ajuste = time.time()

    modelo.fit(
        X_train,
        y_train
    )

    # -----------------------------------------------------
    # 6. EVALUAR VALIDACIÓN
    # -----------------------------------------------------

    predicciones_validacion = modelo.predict(
        X_val
    )

    metricas_validacion = calcular_metricas(
        y_val,
        predicciones_validacion
    )

    # Ridge y Lasso se ajustan en un solo paso y no tienen tasa de
    # aprendizaje: el historial tiene una única iteración.
    # Las pérdidas son el MSE, sin el término de regularización.
    perdida_entrenamiento = float(
        mean_squared_error(
            y_train,
            modelo.predict(X_train)
        )
    )

    historial = [{
        "iteracion": 1,
        "train_loss": perdida_entrenamiento,
        "val_loss": metricas_validacion["rmse"] ** 2,
        "val_mae": metricas_validacion["mae"],
        "val_rmse": metricas_validacion["rmse"],
        "val_r2": metricas_validacion["r2"],
        "learning_rate": None,
        "tiempo_epoca_s": time.time() - inicio_ajuste
    }]

    if callback_historial:
        callback_historial(historial)

    # -----------------------------------------------------
    # 7. EVALUAR PRUEBA
    # -----------------------------------------------------

    predicciones_prueba = modelo.predict(
        X_test
    )

    metricas_prueba = calcular_metricas(
        y_test,
        predicciones_prueba
    )

    # Referencia: predecir siempre la media de entrenamiento.
    media_entrenamiento = float(y_train.mean())

    base_validacion = calcular_metricas(
        y_val,
        np.full(len(y_val), media_entrenamiento)
    )

    base_prueba = calcular_metricas(
        y_test,
        np.full(len(y_test), media_entrenamiento)
    )

    estimador = modelo.named_steps["modelo"]

    alpha_final = float(
        getattr(
            estimador,
            "alpha_",
            getattr(estimador, "alpha", configuracion.get("alpha", 1.0))
        )
    )

    # -----------------------------------------------------
    # 8. GUARDAR MODELO
    # -----------------------------------------------------

    identificador = generar_identificador(
        configuracion,
        version_datos,
        semilla
    )

    ruta_modelo = (
        RUTA_MODELOS
        / f"regresion_{identificador}.joblib"
    )

    guardar_modelo_atomico(
        modelo,
        ruta_modelo
    )

    # -----------------------------------------------------
    # 9. PREPARAR MÉTRICAS
    # -----------------------------------------------------

    metricas = {

        "modelo": "REGRESION_LINEAL",

        "algoritmo": configuracion.get(
            "algoritmo",
            "ridge"
        ),

        "alpha": alpha_final,

        "caracteristicas": str(
            configuracion.get("caracteristicas", "basicas")
        ).lower(),

        "baseline_media_validation_mae": base_validacion["mae"],
        "baseline_media_validation_rmse": base_validacion["rmse"],
        "baseline_media_validation_r2": base_validacion["r2"],
        "baseline_media_test_mae": base_prueba["mae"],
        "baseline_media_test_rmse": base_prueba["rmse"],
        "baseline_media_test_r2": base_prueba["r2"],

        "normalizar": bool(
            configuracion.get(
                "normalizar",
                True
            )
        ),

        "validation_mae": metricas_validacion["mae"],

        "validation_rmse": metricas_validacion["rmse"],

        "validation_r2": metricas_validacion["r2"],

        "test_mae": metricas_prueba["mae"],

        "test_rmse": metricas_prueba["rmse"],

        "test_r2": metricas_prueba["r2"],

        "registros_entrenamiento": len(X_train),

        "registros_validacion": len(X_val),

        "registros_prueba": len(X_test),

        "semilla": int(semilla),

        "version_datos": version_datos
    }

    # -----------------------------------------------------
    # 10. NOTIFICAR FINALIZACIÓN
    # -----------------------------------------------------

    if callback_progreso:

        callback_progreso(
            1,
            1,
            metricas["validation_rmse"],
            100.0
        )

    logging.info(
        "Entrenamiento terminado. Validation RMSE: %.4f | "
        "Validation R2: %.4f",
        metricas["validation_rmse"],
        metricas["validation_r2"]
    )

    return {
        "metricas": metricas,
        "ruta_modelo": str(ruta_modelo),
        "historial": historial,
        "epocas_totales": 1,
        "reanudado_desde": 0,
        "hiperparametros": {
            clave: metricas[clave]
            for clave in (
                "algoritmo", "alpha", "normalizar", "caracteristicas"
            )
        }
    }
