import os
import json
import hashlib
import logging
import tempfile
import time

from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import confusion_matrix, accuracy_score


# =========================================================
# RUTAS DEL PROYECTO
# =========================================================

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_DATOS = (
    RAIZ_PROYECTO
    / "datos"
    / "procesados"
    / "recortes.npy"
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
    format="%(asctime)s [CNN] %(levelname)s: %(message)s"
)

DISPOSITIVO = torch.device("cpu")


# =========================================================
# DEFINIR LA RED CNN
# =========================================================

class RedCNN(nn.Module):

    def __init__(self, canales, filtros, numero_clases):

        super().__init__()

        self.conv1 = nn.Conv2d(
            canales,
            filtros,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            filtros,
            filtros * 2,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2
        )

        self.adaptive_pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.fc = nn.Linear(
            filtros * 2,
            numero_clases
        )

    def forward(self, x):

        x = F.relu(
            self.conv1(x)
        )

        x = self.pool(x)

        x = F.relu(
            self.conv2(x)
        )

        x = self.pool(x)

        x = self.adaptive_pool(x)

        x = torch.flatten(
            x,
            start_dim=1
        )

        x = self.fc(x)

        return x


# =========================================================
# GENERAR IDENTIFICADOR DEL MODELO
# =========================================================

def generar_identificador(
    configuracion,
    version_datos,
    semilla
):

    contenido = {
        "modelo": "CNN",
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
# CARGAR DATOS
# =========================================================

def cargar_datos():

    if not RUTA_DATOS.exists():

        raise FileNotFoundError(
            f"No se encontró el archivo de datos: {RUTA_DATOS}"
        )

    contenido = np.load(
        RUTA_DATOS,
        allow_pickle=True
    )

    if isinstance(contenido, np.ndarray) and contenido.shape == ():

        contenido = contenido.item()

    if not isinstance(contenido, dict):

        raise ValueError(
            "recortes.npy debe contener un diccionario."
        )

    claves_requeridas = [
        "imagenes",
        "categorias",
        "particion"
    ]

    for clave in claves_requeridas:

        if clave not in contenido:

            raise ValueError(
                f"Falta la clave '{clave}' en recortes.npy."
            )

    imagenes = np.asarray(
        contenido["imagenes"]
    )

    categorias = np.asarray(
        contenido["categorias"]
    )

    particiones = np.asarray(
        contenido["particion"]
    )

    if len(imagenes) == 0:

        raise ValueError(
            "No existen imágenes en recortes.npy."
        )

    if not (
        len(imagenes) == len(categorias) == len(particiones)
    ):

        raise ValueError(
            "Las imágenes, categorías y particiones "
            "deben tener la misma cantidad de elementos."
        )

    return imagenes, categorias, particiones


# =========================================================
# PREPARAR IMÁGENES
# =========================================================

def preparar_imagenes(imagenes, tamano_imagen):

    imagenes = np.asarray(
        imagenes,
        dtype=np.float32
    )

    # Aceptar imágenes en escala de grises:
    # (cantidad, alto, ancho)

    if imagenes.ndim == 3:

        imagenes = np.expand_dims(
            imagenes,
            axis=-1
        )

    if imagenes.ndim != 4:

        raise ValueError(
            "Las imágenes deben tener formato "
            "(N, alto, ancho, canales) o (N, alto, ancho)."
        )

    # Convertir de NHWC a NCHW.

    if imagenes.shape[-1] in (1, 3):

        imagenes = np.transpose(
            imagenes,
            (0, 3, 1, 2)
        )

    elif imagenes.shape[1] not in (1, 3):

        raise ValueError(
            "Las imágenes deben tener 1 o 3 canales."
        )

    if not np.isfinite(imagenes).all():

        raise ValueError(
            "Las imágenes contienen valores no válidos."
        )

    if imagenes.min() < 0:

        raise ValueError(
            "Las imágenes no deben contener valores negativos."
        )

    if imagenes.max() > 1:

        imagenes = imagenes / 255.0

    tensor_imagenes = torch.tensor(
        imagenes,
        dtype=torch.float32
    )

    # Cambiar al tamaño solicitado por la configuración.

    tensor_imagenes = F.interpolate(
        tensor_imagenes,
        size=(tamano_imagen, tamano_imagen),
        mode="bilinear",
        align_corners=False
    )

    return tensor_imagenes


# =========================================================
# SEPARAR PARTICIONES
# =========================================================

def separar_datos(imagenes, etiquetas, particiones):

    particiones = np.array([
        str(valor).strip().lower()
        for valor in particiones
    ])

    entrenamiento = particiones == "entrenamiento"
    validacion = particiones == "validacion"
    prueba = particiones == "prueba"

    if not entrenamiento.any():

        raise ValueError(
            "No existen imágenes de entrenamiento."
        )

    if not validacion.any():

        raise ValueError(
            "No existen imágenes de validación."
        )

    if not prueba.any():

        raise ValueError(
            "No existen imágenes de prueba."
        )

    return (
        imagenes[entrenamiento],
        etiquetas[entrenamiento],
        imagenes[validacion],
        etiquetas[validacion],
        imagenes[prueba],
        etiquetas[prueba]
    )


# =========================================================
# AUMENTO DE DATOS
# =========================================================

def aumentar_lote(imagenes, generador, desplazamiento=4):
    """
    Volteo horizontal, traslación de hasta `desplazamiento` píxeles y
    cambio de brillo/contraste. Usa el generador del entrenamiento para
    que sea reproducible con la semilla y con la reanudación.
    """

    n, _, alto, ancho = imagenes.shape

    volteo = torch.rand(n, generator=generador) < 0.5

    imagenes = torch.where(
        volteo.view(-1, 1, 1, 1),
        imagenes.flip(3),
        imagenes
    )

    relleno = F.pad(
        imagenes,
        (desplazamiento,) * 4,
        mode="replicate"
    )

    saltos = torch.randint(
        0,
        2 * desplazamiento + 1,
        (n, 2),
        generator=generador
    )

    imagenes = torch.stack([
        relleno[
            i,
            :,
            saltos[i, 0]:saltos[i, 0] + alto,
            saltos[i, 1]:saltos[i, 1] + ancho
        ]
        for i in range(n)
    ])

    brillo = 0.8 + 0.4 * torch.rand(n, 1, 1, 1, generator=generador)
    contraste = 0.8 + 0.4 * torch.rand(n, 1, 1, 1, generator=generador)

    media = imagenes.mean(dim=(1, 2, 3), keepdim=True)

    imagenes = (imagenes - media) * contraste + media * brillo

    return imagenes.clamp(0.0, 1.0)


# =========================================================
# EVALUAR MODELO
# =========================================================

def evaluar_modelo(modelo, imagenes, etiquetas):

    modelo.eval()

    with torch.no_grad():

        salidas = modelo(
            imagenes.to(DISPOSITIVO)
        )

        perdida = float(
            F.cross_entropy(
                salidas,
                etiquetas.to(DISPOSITIVO)
            ).item()
        )

        predicciones = torch.argmax(
            salidas,
            dim=1
        )

    valores_reales = etiquetas.cpu().numpy()

    valores_predichos = predicciones.cpu().numpy()

    exactitud = float(
        accuracy_score(
            valores_reales,
            valores_predichos
        )
    )

    matriz = confusion_matrix(
        valores_reales,
        valores_predichos,
        labels=list(range(modelo.fc.out_features))
    )

    return {
        "loss": perdida,
        "accuracy": exactitud,
        "matriz_confusion": matriz.tolist()
    }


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
        suffix=".pth",
        dir=ruta_destino.parent
    )

    os.close(descriptor)

    try:

        torch.save(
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

def guardar_modelo_atomico(contenido, ruta_destino):

    guardar_archivo_atomico(
        contenido,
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
# CARGAR CHECKPOINT
# =========================================================

def cargar_checkpoint(ruta_checkpoint):

    try:

        return torch.load(
            ruta_checkpoint,
            map_location=DISPOSITIVO,
            weights_only=False
        )

    except TypeError:

        return torch.load(
            ruta_checkpoint,
            map_location=DISPOSITIVO
        )


# =========================================================
# ENTRENAR CNN
# =========================================================

def entrenar_cnn(
    configuracion,
    version_datos,
    semilla,
    callback_progreso=None,
    callback_historial=None
):

    logging.info(
        "Iniciando entrenamiento CNN."
    )

    # -----------------------------------------------------
    # 1. CONFIGURAR HIPERPARÁMETROS
    # -----------------------------------------------------

    filtros = int(
        configuracion.get(
            "filtros",
            16
        )
    )

    tasa_aprendizaje = float(
        configuracion.get(
            "tasa_aprendizaje",
            0.001
        )
    )

    tamano_imagen = int(
        configuracion.get(
            "tamano_imagen",
            64
        )
    )

    epocas = int(
        configuracion.get(
            "epocas",
            50
        )
    )

    batch_size = int(
        configuracion.get(
            "batch_size",
            32
        )
    )

    if filtros <= 0:

        raise ValueError(
            "El número de filtros debe ser mayor que cero."
        )

    if tasa_aprendizaje <= 0:

        raise ValueError(
            "La tasa de aprendizaje debe ser mayor que cero."
        )

    if tamano_imagen < 4:

        raise ValueError(
            "El tamaño de imagen debe ser de al menos 4."
        )

    if epocas <= 0:

        raise ValueError(
            "El número de épocas debe ser mayor que cero."
        )

    if batch_size <= 0:

        raise ValueError(
            "El tamaño del lote debe ser mayor que cero."
        )

    # Opciones para mejorar la generalización (desactivadas por
    # defecto para conservar el comportamiento anterior).
    normalizar_imagenes = bool(
        configuracion.get("normalizar_imagenes", False)
    )

    aumento = bool(
        configuracion.get("aumento", False)
    )

    # Épocas sin mejora de val_loss antes de detener (0 = sin parada).
    paciencia = int(
        configuracion.get("paciencia", 0)
    )

    if paciencia < 0:

        raise ValueError(
            "La paciencia no puede ser negativa."
        )

    # -----------------------------------------------------
    # 2. CONFIGURAR SEMILLA
    # -----------------------------------------------------

    semilla = int(semilla)

    np.random.seed(semilla)

    torch.manual_seed(semilla)

    torch.use_deterministic_algorithms(True)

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
        / f"cnn_{identificador}_checkpoint.pth"
    )

    # -----------------------------------------------------
    # 4. CARGAR DATOS
    # -----------------------------------------------------

    imagenes, categorias, particiones = cargar_datos()

    # -----------------------------------------------------
    # 5. PREPARAR CATEGORÍAS
    # -----------------------------------------------------

    categorias = np.array([
        str(valor).strip()
        for valor in categorias
    ])

    if np.any(categorias == ""):

        raise ValueError(
            "Existen imágenes sin categoría."
        )

    clases = sorted(
        np.unique(categorias).tolist()
    )

    if len(clases) < 2:

        raise ValueError(
            "La CNN necesita al menos dos categorías."
        )

    mapa_clases = {
        categoria: indice
        for indice, categoria in enumerate(clases)
    }

    etiquetas = np.array([
        mapa_clases[categoria]
        for categoria in categorias
    ], dtype=np.int64)

    # -----------------------------------------------------
    # 6. PREPARAR IMÁGENES
    # -----------------------------------------------------

    imagenes = preparar_imagenes(
        imagenes,
        tamano_imagen
    )

    etiquetas = torch.tensor(
        etiquetas,
        dtype=torch.long
    )

    # -----------------------------------------------------
    # 7. SEPARAR PARTICIONES
    # -----------------------------------------------------

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    ) = separar_datos(
        imagenes,
        etiquetas,
        particiones
    )

    if len(np.unique(y_train.numpy())) != len(clases):

        raise ValueError(
            "Todas las categorías deben estar presentes "
            "en la partición de entrenamiento."
        )

    logging.info(
        "Imágenes: entrenamiento=%s, validación=%s, prueba=%s",
        len(X_train),
        len(X_val),
        len(X_test)
    )

    # Media y desviación por canal, solo con entrenamiento.
    if normalizar_imagenes:

        media_canal = X_train.mean(dim=(0, 2, 3), keepdim=True)

        desv_canal = X_train.std(
            dim=(0, 2, 3),
            keepdim=True
        ).clamp_min(1e-6)

    else:

        media_canal = torch.zeros(1, X_train.shape[1], 1, 1)
        desv_canal = torch.ones(1, X_train.shape[1], 1, 1)

    def normalizar(lote):
        return (lote - media_canal) / desv_canal

    X_val = normalizar(X_val)
    X_test = normalizar(X_test)

    # -----------------------------------------------------
    # 8. CREAR DATASET Y CARGADOR
    # -----------------------------------------------------

    generador = torch.Generator()

    generador.manual_seed(semilla)

    dataset = TensorDataset(
        X_train,
        y_train
    )

    cargador = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generador
    )

    # -----------------------------------------------------
    # 9. CREAR MODELO Y OPTIMIZADOR
    # -----------------------------------------------------

    canales = X_train.shape[1]

    modelo = RedCNN(
        canales,
        filtros,
        len(clases)
    ).to(DISPOSITIVO)

    criterio = nn.CrossEntropyLoss()

    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=tasa_aprendizaje
    )

    epoca_inicial = 0
    historial = []

    mejor_perdida = float("inf")
    mejor_estado = None
    sin_mejora = 0

    # -----------------------------------------------------
    # 10. RECUPERAR CHECKPOINT SI EXISTE
    # -----------------------------------------------------

    if ruta_checkpoint.exists():

        logging.info(
            "Se encontró un checkpoint. Recuperando entrenamiento."
        )

        checkpoint = cargar_checkpoint(
            ruta_checkpoint
        )

        if checkpoint.get("identificador") == identificador:

            modelo.load_state_dict(
                checkpoint["modelo_state_dict"]
            )

            optimizador.load_state_dict(
                checkpoint["optimizador_state_dict"]
            )

            generador.set_state(
                checkpoint["generador_estado"]
            )

            torch.set_rng_state(
                checkpoint["estado_rng_torch"]
            )

            np.random.set_state(
                checkpoint["estado_rng_numpy"]
            )

            epoca_inicial = int(
                checkpoint["epoca"]
            )

            mejor_perdida = checkpoint.get(
                "mejor_perdida",
                float("inf")
            )
            mejor_estado = checkpoint.get("mejor_estado")
            sin_mejora = int(checkpoint.get("sin_mejora", 0))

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
    # 11. ENTRENAR MODELO
    # -----------------------------------------------------

    if callback_progreso:

        callback_progreso(
            epoca_inicial,
            epocas,
            0.0,
            (epoca_inicial / epocas) * 100.0
        )

    epoca = epoca_inicial

    for epoca in range(epoca_inicial + 1, epocas + 1):

        if paciencia and sin_mejora >= paciencia:
            epoca -= 1
            break

        inicio_epoca = time.time()

        modelo.train()

        perdida_total = 0.0

        total_muestras = 0

        for imagenes_lote, etiquetas_lote in cargador:

            if aumento:
                imagenes_lote = aumentar_lote(
                    imagenes_lote,
                    generador
                )

            imagenes_lote = normalizar(imagenes_lote).to(
                DISPOSITIVO
            )

            etiquetas_lote = etiquetas_lote.to(
                DISPOSITIVO
            )

            optimizador.zero_grad()

            salidas = modelo(
                imagenes_lote
            )

            perdida = criterio(
                salidas,
                etiquetas_lote
            )

            perdida.backward()

            optimizador.step()

            cantidad = len(imagenes_lote)

            perdida_total += (
                perdida.item() * cantidad
            )

            total_muestras += cantidad

        perdida_promedio = (
            perdida_total / total_muestras
        )

        progreso = (
            epoca / epocas
        ) * 100.0

        logging.info(
            "Época %s/%s | Pérdida: %.4f",
            epoca,
            epocas,
            perdida_promedio
        )

        metricas_epoca = evaluar_modelo(
            modelo,
            X_val,
            y_val
        )

        historial.append({
            "epoca": epoca,
            "train_loss": float(perdida_promedio),
            "val_loss": metricas_epoca["loss"],
            "val_accuracy": metricas_epoca["accuracy"],
            "learning_rate": optimizador.param_groups[0]["lr"],
            "tiempo_epoca_s": time.time() - inicio_epoca
        })

        if metricas_epoca["loss"] < mejor_perdida:

            mejor_perdida = metricas_epoca["loss"]
            mejor_estado = {
                clave: valor.detach().clone()
                for clave, valor in modelo.state_dict().items()
            }
            sin_mejora = 0

        else:

            sin_mejora += 1

        # Guardar el estado completo al finalizar la época.

        contenido_checkpoint = {
            "identificador": identificador,
            "epoca": epoca,
            "modelo_state_dict": modelo.state_dict(),
            "optimizador_state_dict": optimizador.state_dict(),
            "generador_estado": generador.get_state(),
            "estado_rng_torch": torch.get_rng_state(),
            "estado_rng_numpy": np.random.get_state(),
            "historial": historial,
            "mejor_perdida": mejor_perdida,
            "mejor_estado": mejor_estado,
            "sin_mejora": sin_mejora
        }

        guardar_checkpoint(
            contenido_checkpoint,
            ruta_checkpoint
        )

        if callback_historial:
            callback_historial(historial)

        if callback_progreso:

            callback_progreso(
                epoca,
                epocas,
                float(perdida_promedio),
                float(progreso)
            )

    # Con parada anticipada se conservan los pesos de mejor val_loss.
    if paciencia and mejor_estado is not None:

        modelo.load_state_dict(mejor_estado)

    epocas_ejecutadas = max(epoca, epoca_inicial)

    if callback_progreso and epocas_ejecutadas < epocas:

        callback_progreso(
            epocas_ejecutadas,
            epocas,
            float(historial[-1]["train_loss"]) if historial else 0.0,
            100.0
        )

    # -----------------------------------------------------
    # 12. EVALUAR VALIDACIÓN
    # -----------------------------------------------------

    metricas_validacion = evaluar_modelo(
        modelo,
        X_val,
        y_val
    )

    # -----------------------------------------------------
    # 13. EVALUAR PRUEBA
    # -----------------------------------------------------

    metricas_prueba = evaluar_modelo(
        modelo,
        X_test,
        y_test
    )

    # -----------------------------------------------------
    # 14. GUARDAR MODELO FINAL
    # -----------------------------------------------------

    ruta_modelo = (
        RUTA_MODELOS
        / f"cnn_{identificador}.pth"
    )

    contenido_modelo = {

        "modelo": "CNN",

        "state_dict": modelo.state_dict(),

        "canales": canales,

        "filtros": filtros,

        "numero_clases": len(clases),

        "clases": clases,

        "tamano_imagen": tamano_imagen,

        "media_canal": media_canal.flatten().tolist(),

        "desv_canal": desv_canal.flatten().tolist(),

        "version_datos": version_datos,

        "semilla": semilla

    }

    guardar_modelo_atomico(
        contenido_modelo,
        ruta_modelo
    )

    # -----------------------------------------------------
    # 15. PREPARAR MÉTRICAS
    # -----------------------------------------------------

    metricas = {

        "modelo": "CNN",

        "filtros": filtros,

        "tasa_aprendizaje": tasa_aprendizaje,

        "tamano_imagen": tamano_imagen,

        "epocas": epocas,

        "batch_size": batch_size,

        "normalizar_imagenes": normalizar_imagenes,

        "aumento": aumento,

        "paciencia": paciencia,

        "epocas_ejecutadas": epocas_ejecutadas,

        "validation_loss": (
            metricas_validacion["loss"]
        ),

        "validation_accuracy": (
            metricas_validacion["accuracy"]
        ),

        "validation_matriz_confusion": (
            metricas_validacion["matriz_confusion"]
        ),

        "test_loss": (
            metricas_prueba["loss"]
        ),

        "test_accuracy": (
            metricas_prueba["accuracy"]
        ),

        "test_matriz_confusion": (
            metricas_prueba["matriz_confusion"]
        ),

        "categorias": clases,

        "registros_entrenamiento": len(X_train),

        "registros_validacion": len(X_val),

        "registros_prueba": len(X_test),

        "semilla": semilla,

        "version_datos": version_datos

    }

    logging.info(
        "Entrenamiento CNN terminado. "
        "Validation accuracy: %.4f | Test accuracy: %.4f",
        metricas["validation_accuracy"],
        metricas["test_accuracy"]
    )

    return {
        "metricas": metricas,
        "ruta_modelo": str(ruta_modelo),
        "historial": historial,
        "epocas_totales": epocas_ejecutadas,
        "reanudado_desde": epoca_inicial,
        "hiperparametros": {
            clave: metricas[clave]
            for clave in (
                "filtros",
                "tasa_aprendizaje",
                "tamano_imagen",
                "epocas",
                "batch_size",
                "normalizar_imagenes",
                "aumento",
                "paciencia"
            )
        }
    }