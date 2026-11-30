import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    accuracy_score,
    confusion_matrix
)


def evaluar_regresion(valores_reales, predicciones):
    """
    Calcula las métricas de evaluación para modelos de regresión.
    """

    rmse = np.sqrt(
        mean_squared_error(valores_reales, predicciones)
    )

    r2 = r2_score(
        valores_reales,
        predicciones
    )

    return {
        "rmse": float(rmse),
        "r2": float(r2)
    }


def evaluar_clasificacion(valores_reales, predicciones, clases=None):
    """
    Calcula las métricas de evaluación para modelos de clasificación.
    """

    accuracy = accuracy_score(
        valores_reales,
        predicciones
    )

    matriz = confusion_matrix(
        valores_reales,
        predicciones,
        labels=clases
    )

    return {
        "accuracy": float(accuracy),
        "matriz_confusion": matriz.tolist()
    }
