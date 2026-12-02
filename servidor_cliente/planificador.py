from itertools import product

# =========================================================
# CONFIGURACION DEL CONJUNTO DE REFERENCIA
# =========================================================

# Los valores concretos son configurables porque el documento
# define las dimensiones del Grid Search, pero no todos sus valores.

GRID_REGRESION_LINEAL = {
    "algoritmo": ["ridge", "lasso"],
    "alpha": [0.01, 0.1, 1.0, 10.0]
}

# Lo que va fijo en la configuracion de cada modelo del conjunto de
# referencia. Las caracteristicas geometricas salieron mejor, y asi la
# lineal queda en 8 trabajos y el total en 34 como pide el documento.
BASE_REFERENCIA = {
    "REGRESION_LINEAL": {"caracteristicas": "geometricas"},
    "MLP": {},
    "CNN": {}
}

GRID_MLP = {
    "capas_ocultas": [
        [32],
        [64],
        [64, 32]
    ],
    "tasa_aprendizaje": [
        0.001,
        0.01,
        0.1
    ],
    "epocas": [
        50,
        100
    ]
}

GRID_CNN = {
    "filtros": [
        16,
        32
    ],
    "tasa_aprendizaje": [
        0.001,
        0.01
    ],
    "tamano_imagen": [
        32,
        64
    ]
}


MODELOS_PERMITIDOS = (
    "REGRESION_LINEAL",
    "MLP",
    "CNN"
)


# =========================================================
# GENERAR COMBINACIONES
# =========================================================

def generar_combinaciones(espacio_busqueda):

    if not isinstance(espacio_busqueda, dict):
        raise ValueError(
            "El espacio de búsqueda debe ser un diccionario."
        )

    if not espacio_busqueda:
        raise ValueError(
            "El espacio de búsqueda está vacío."
        )

    nombres = list(espacio_busqueda.keys())
    valores = []

    for nombre in nombres:

        opciones = espacio_busqueda[nombre]

        if not isinstance(opciones, list):
            raise ValueError(
                f"El hiperparámetro '{nombre}' debe tener una lista."
            )

        if len(opciones) == 0:
            raise ValueError(
                f"El hiperparámetro '{nombre}' no tiene opciones."
            )

        valores.append(opciones)

    combinaciones = []

    for valores_actuales in product(*valores):

        configuracion = dict(
            zip(nombres, valores_actuales)
        )

        combinaciones.append(configuracion)

    return combinaciones


# =========================================================
# OBTENER GRID SEARCH DE REFERENCIA
# =========================================================

def obtener_grid_referencia(tipo_modelo):

    tipo_modelo = tipo_modelo.upper()

    if tipo_modelo == "REGRESION_LINEAL":
        return dict(GRID_REGRESION_LINEAL)

    if tipo_modelo == "MLP":
        return dict(GRID_MLP)

    if tipo_modelo == "CNN":
        return dict(GRID_CNN)

    raise ValueError(
        "Modelo no soportado. "
        "Use REGRESION_LINEAL, MLP o CNN."
    )


# =========================================================
# CREAR TRABAJOS PARA UN GRID SEARCH
# =========================================================

def crear_trabajos_grid(
    tipo_modelo,
    espacio_busqueda,
    configuracion_base,
    version_datos,
    semilla
):

    tipo_modelo = tipo_modelo.upper()

    if tipo_modelo not in MODELOS_PERMITIDOS:
        raise ValueError(
            f"Modelo no soportado: {tipo_modelo}"
        )

    if not isinstance(configuracion_base, dict):
        raise ValueError(
            "La configuración base debe ser un diccionario."
        )

    if not version_datos:
        raise ValueError(
            "Debe especificarse la versión de los datos."
        )

    combinaciones = generar_combinaciones(
        espacio_busqueda
    )

    trabajos = []

    for combinacion in combinaciones:

        configuracion = dict(configuracion_base)

        configuracion.update(combinacion)

        trabajos.append({
            "tipo_modelo": tipo_modelo,
            "configuracion": configuracion,
            "version_datos": version_datos,
            "semilla": int(semilla)
        })

    return trabajos


# =========================================================
# CREAR EL CONJUNTO DE REFERENCIA COMPLETO
# =========================================================

def crear_conjunto_referencia(
    version_datos="v1.0-mini",
    semilla=42
):

    configuracion_base = {
        "particion": "por_escena",
        "semilla": int(semilla)
    }

    trabajos = []

    modelos = [
        "REGRESION_LINEAL",
        "MLP",
        "CNN"
    ]

    for modelo in modelos:

        espacio = obtener_grid_referencia(modelo)

        base_modelo = dict(configuracion_base)
        base_modelo.update(BASE_REFERENCIA[modelo])

        trabajos_modelo = crear_trabajos_grid(
            tipo_modelo=modelo,
            espacio_busqueda=espacio,
            configuracion_base=base_modelo,
            version_datos=version_datos,
            semilla=semilla
        )

        trabajos.extend(trabajos_modelo)

    return trabajos


# =========================================================
# RESUMEN DEL CONJUNTO DE TRABAJOS
# =========================================================

def obtener_resumen(trabajos):

    resumen = {
        "REGRESION_LINEAL": 0,
        "MLP": 0,
        "CNN": 0,
        "TOTAL": 0
    }

    for trabajo in trabajos:

        tipo = trabajo["tipo_modelo"]

        if tipo in resumen:
            resumen[tipo] += 1

        resumen["TOTAL"] += 1

    return resumen


# =========================================================
# COMPROBAR EL CONJUNTO DE REFERENCIA
# =========================================================

def comprobar_conjunto_referencia():

    trabajos = crear_conjunto_referencia()

    resumen = obtener_resumen(trabajos)

    esperado = {
        "REGRESION_LINEAL": 8,
        "MLP": 18,
        "CNN": 8,
        "TOTAL": 34
    }

    if resumen != esperado:
        raise RuntimeError(
            "El conjunto de referencia no contiene "
            "las cantidades de trabajos esperadas. "
            f"Resultado: {resumen}"
        )

    return resumen


# =========================================================
# PRUEBA DEL PLANIFICADOR
# =========================================================

if __name__ == "__main__":

    print("\n====================================")
    print(" PLANIFICADOR DE PIPELINES")
    print("====================================")

    resumen = comprobar_conjunto_referencia()

    print("\nConjunto de referencia generado correctamente.")

    print(
        f"Regresión lineal: "
        f"{resumen['REGRESION_LINEAL']} trabajos"
    )

    print(
        f"MLP: {resumen['MLP']} trabajos"
    )

    print(
        f"CNN: {resumen['CNN']} trabajos"
    )

    print("------------------------------------")

    print(
        f"TOTAL: {resumen['TOTAL']} trabajos"
    )
