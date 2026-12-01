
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
from sklearn.neural_network import MLPRegressor

from modelos.regresion_lineal import CaracteristicasGeometricas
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

RUTA_CHECKPOINTS = (
    RAIZ_PROYECTO
    / "resultados"
    / "checkpoints"
)


# =========================================================
# CONFIGURACIÓN
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [MLP] %(levelname)s: %(message)s"
)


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

    columna_particion = columnas["particion"]

    valores_validos = {
        "entrenamiento",
        "validacion",
        "prueba"
    }

    valores_existentes = {
        str(valor).strip().lower()
        for valor in datos[columna_particion].dropna().unique()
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
# CREAR PREPROCESADOR
# =========================================================

def crear_preprocesador(columnas, normalizar, caracteristicas="basicas"):

    columnas_numericas = [
        columnas["distancia"],
        columnas["ancho"],
        columnas["largo"],
        columnas["alto"],
        columnas["visibilidad"]
    ]

    columna_categorica = columnas["categoria"]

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
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "codificador",
                OneHotEncoder(handle_unknown="ignore")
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
                [columna_categorica]
            )
        ]
    )

    return preprocesador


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
        "modelo": "MLP",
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
# GUARDAR ARCHIVO DE FORMA ATÓMICA
# =========================================================

def guardar_archivo_atomico(contenido, ruta_destino):

    ruta_destino.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    descriptor, ruta_temporal = tempfile.mkstemp(
        prefix="archivo_temporal_",
        suffix=".joblib",
        dir=ruta_destino.parent
    )

    os.close(descriptor)

    try:

        joblib.dump(
            contenido,
            ruta_temporal
        )

        os.replace(
            ruta_temporal,
            ruta_destino
        )

    except Exception:

        if os.path.exists(ruta_temporal):
            os.remove(ruta_temporal)

        raise


# =========================================================
# GUARDAR MODELO DE FORMA ATÓMICA
# =========================================================

def guardar_modelo_atomico(modelo, ruta_destino):

    guardar_archivo_atomico(
        modelo,
        ruta_destino
    )


# =========================================================
# GUARDAR CHECKPOINT
# =========================================================

def guardar_checkpoint(contenido, ruta_destino):

    guardar_archivo_atomico(
        contenido,
        ruta_destino
    )


# =========================================================
# ENTRENAR MLP
# =========================================================

def entrenar_mlp(
    configuracion,
    version_datos,
    semilla,
    callback_progreso=None,
    callback_historial=None
):

    logging.info(
        "Iniciando entrenamiento MLP."
    )

    # -----------------------------------------------------
    # 1. CONFIGURAR COLUMNAS
    # -----------------------------------------------------

    columnas = obtener_columnas(
        configuracion
    )

    # -----------------------------------------------------
    # 2. CONFIGURAR HIPERPARÁMETROS
    # -----------------------------------------------------

    capas_ocultas = configuracion.get(
        "capas_ocultas",
        [64, 32]
    )

    tasa_aprendizaje = float(
        configuracion.get(
            "tasa_aprendizaje",
            0.001
        )
    )

    epocas = int(
        configuracion.get(
            "epocas",
            100
        )
    )

    normalizar = bool(
        configuracion.get(
            "normalizar",
            True
        )
    )

    # Escalar el objetivo: el MLP ajusta (y - media) / desviación de
    # entrenamiento y las predicciones se devuelven en la escala original.
    escalar_objetivo = bool(
        configuracion.get(
            "escalar_objetivo",
            False
        )
    )

    caracteristicas = str(
        configuracion.get(
            "caracteristicas",
            "basicas"
        )
    ).lower()

    if caracteristicas not in ("basicas", "geometricas"):

        raise ValueError(
            "Características no soportadas. Utilice: "
            "basicas, geometricas."
        )

    if not isinstance(capas_ocultas, (list, tuple)) or not capas_ocultas:

        raise ValueError(
            "capas_ocultas debe ser una lista de números."
        )

    capas_ocultas = tuple(
        int(neuronas)
        for neuronas in capas_ocultas
    )

    if any(neuronas <= 0 for neuronas in capas_ocultas):

        raise ValueError(
            "Las capas ocultas deben tener al menos una neurona."
        )

    if tasa_aprendizaje <= 0:

        raise ValueError(
            "La tasa de aprendizaje debe ser mayor que cero."
        )

    if epocas <= 0:

        raise ValueError(
            "El número de épocas debe ser mayor que cero."
        )

    semilla = int(semilla)

    # -----------------------------------------------------
    # 3. GENERAR IDENTIFICADOR
    # -----------------------------------------------------

    identificador = generar_identificador(
        configuracion,
        version_datos,
        semilla
    )

    ruta_checkpoint = (
        RUTA_CHECKPOINTS
        / f"mlp_{identificador}_checkpoint.joblib"
    )

    # -----------------------------------------------------
    # 4. CARGAR DATOS
    # -----------------------------------------------------

    datos = cargar_datos(
        RUTA_DATOS
    )

    validar_columnas(
        datos,
        columnas
    )

    # -----------------------------------------------------
    # 5. SEPARAR PARTICIONES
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
    # 6. CREAR O RECUPERAR PREPROCESADOR Y MODELO
    # -----------------------------------------------------

    modelo = MLPRegressor(
        hidden_layer_sizes=capas_ocultas,
        learning_rate_init=tasa_aprendizaje,
        max_iter=1,
        warm_start=True,
        random_state=semilla,
        early_stopping=False
    )

    preprocesador = None
    epoca_inicial = 0
    historial = []

    if ruta_checkpoint.exists():

        logging.info(
            "Se encontró un checkpoint. Recuperando entrenamiento."
        )

        checkpoint = joblib.load(
            ruta_checkpoint
        )

        if checkpoint.get("identificador") == identificador:

            modelo = checkpoint["modelo"]

            preprocesador = checkpoint["preprocesador"]

            epoca_inicial = int(
                checkpoint["epoca"]
            )

            # Los checkpoints antiguos no incluyen historial.
            historial = list(
                checkpoint.get("historial", [])
            )

            logging.info(
                "Entrenamiento recuperado desde la época %s.",
                epoca_inicial
            )

        else:

            logging.warning(
                "El checkpoint no corresponde a esta configuración."
            )

    # -----------------------------------------------------
    # 7. PREPROCESAR DATOS
    # -----------------------------------------------------

    if preprocesador is None:

        preprocesador = crear_preprocesador(
            columnas,
            normalizar,
            caracteristicas
        )

        X_train = preprocesador.fit_transform(
            X_train
        )

    else:

        X_train = preprocesador.transform(
            X_train
        )

    X_val = preprocesador.transform(
        X_val
    )

    X_test = preprocesador.transform(
        X_test
    )

    # Escala del objetivo (solo con entrenamiento).
    if escalar_objetivo:

        media_objetivo = float(y_train.mean())
        desviacion_objetivo = float(y_train.std()) or 1.0

    else:

        media_objetivo = 0.0
        desviacion_objetivo = 1.0

    y_ajuste = (
        np.asarray(y_train, dtype=float) - media_objetivo
    ) / desviacion_objetivo

    def predecir(entradas):

        return (
            modelo.predict(entradas) * desviacion_objetivo
            + media_objetivo
        )

    # -----------------------------------------------------
    # 8. ENTRENAR MODELO Y GUARDAR CHECKPOINTS
    # -----------------------------------------------------

    if callback_progreso:

        callback_progreso(
            epoca_inicial,
            epocas,
            0.0,
            (epoca_inicial / epocas) * 100.0
        )

    for epoca in range(epoca_inicial + 1, epocas + 1):

        inicio_epoca = time.time()

        modelo.fit(
            X_train,
            y_ajuste
        )

        perdida = float(
            modelo.loss_
        )

        progreso = (
            epoca / epocas
        ) * 100.0

        # train_loss y val_loss usan la misma definición (MSE) para
        # que las curvas sean comparables.
        metricas_epoca = calcular_metricas(
            y_val,
            predecir(X_val)
        )

        historial.append({
            "epoca": epoca,
            "train_loss": float(
                mean_squared_error(
                    y_train,
                    predecir(X_train)
                )
            ),
            "val_loss": metricas_epoca["rmse"] ** 2,
            "val_mae": metricas_epoca["mae"],
            "val_rmse": metricas_epoca["rmse"],
            "val_r2": metricas_epoca["r2"],
            "learning_rate": modelo.learning_rate_init,
            "tiempo_epoca_s": time.time() - inicio_epoca
        })

        contenido_checkpoint = {
            "identificador": identificador,
            "epoca": epoca,
            "preprocesador": preprocesador,
            "modelo": modelo,
            "historial": historial
        }

        guardar_checkpoint(
            contenido_checkpoint,
            ruta_checkpoint
        )

        if callback_historial:
            callback_historial(historial)

        logging.info(
            "Época %s/%s | Pérdida: %.4f",
            epoca,
            epocas,
            perdida
        )

        if callback_progreso:

            callback_progreso(
                epoca,
                epocas,
                perdida,
                progreso
            )

    # -----------------------------------------------------
    # 9. EVALUAR VALIDACIÓN
    # -----------------------------------------------------

    predicciones_validacion = predecir(
        X_val
    )

    metricas_validacion = calcular_metricas(
        y_val,
        predicciones_validacion
    )

    # -----------------------------------------------------
    # 10. EVALUAR PRUEBA
    # -----------------------------------------------------

    predicciones_prueba = predecir(
        X_test
    )

    metricas_prueba = calcular_metricas(
        y_test,
        predicciones_prueba
    )

    # -----------------------------------------------------
    # 11. GUARDAR MODELO FINAL
    # -----------------------------------------------------

    ruta_modelo = (
        RUTA_MODELOS
        / f"mlp_{identificador}.joblib"
    )

    contenido_modelo = {
        "preprocesador": preprocesador,
        "modelo": modelo,
        "objetivo": {
            "media": media_objetivo,
            "desviacion": desviacion_objetivo
        }
    }

    guardar_modelo_atomico(
        contenido_modelo,
        ruta_modelo
    )

    # -----------------------------------------------------
    # 12. PREPARAR MÉTRICAS
    # -----------------------------------------------------

    metricas = {

        "modelo": "MLP",

        "capas_ocultas": list(capas_ocultas),

        "tasa_aprendizaje": tasa_aprendizaje,

        "epocas": epocas,

        "normalizar": normalizar,

        "escalar_objetivo": escalar_objetivo,

        "caracteristicas": caracteristicas,

        "validation_mae": metricas_validacion["mae"],

        "validation_rmse": metricas_validacion["rmse"],

        "validation_r2": metricas_validacion["r2"],

        "test_mae": metricas_prueba["mae"],

        "test_rmse": metricas_prueba["rmse"],

        "test_r2": metricas_prueba["r2"],

        "registros_entrenamiento": len(y_train),

        "registros_validacion": len(y_val),

        "registros_prueba": len(y_test),

        "semilla": semilla,

        "version_datos": version_datos

    }

    logging.info(
        "Entrenamiento MLP terminado. "
        "Validation RMSE: %.4f | Validation R2: %.4f",
        metricas["validation_rmse"],
        metricas["validation_r2"]
    )

    return {
        "metricas": metricas,
        "ruta_modelo": str(ruta_modelo),
        "historial": historial,
        "epocas_totales": epocas,
        "reanudado_desde": epoca_inicial,
        "hiperparametros": {
            clave: metricas[clave]
            for clave in (
                "capas_ocultas",
                "tasa_aprendizaje",
                "epocas",
                "normalizar",
                "escalar_objetivo",
                "caracteristicas"
            )
        }
    }