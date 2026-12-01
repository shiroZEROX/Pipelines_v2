"""
Compara la regresion lineal antes y despues con los mismos splits y
la misma semilla. Los hiperparametros se eligieron solo con train
(validacion cruzada por escena) y val; test solo se reporta.

    python resultados/comparar_lineal.py
"""
import sys, json, logging
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import modelos.regresion_lineal as rl

SEMILLA = 42
PROC = RAIZ / "datos" / "procesados"

CASOS = [
    ("ANTES  csv v1 (visibilidad=0), ridge a=1, basicas", "objetos_v1.csv", {}),
    ("csv v2 (visibilidad real), ridge a=1, basicas", "objetos.csv", {}),
    ("DESPUES csv v2, RidgeCV, geometricas", "objetos.csv",
     {"algoritmo": "ridgecv", "caracteristicas": "geometricas"}),
    ("csv v2, ElasticNetCV, geometricas", "objetos.csv",
     {"algoritmo": "elasticnet", "caracteristicas": "geometricas"}),
]

logging.getLogger().setLevel(logging.WARNING)

filas = []
for nombre, csv, cfg in CASOS:
    rl.RUTA_DATOS = PROC / csv
    rl.RUTA_MODELOS = RAIZ / "resultados" / "modelos"
    m = rl.entrenar_regresion(cfg, "comparacion", SEMILLA)["metricas"]
    filas.append((nombre, m))

def linea(n, v):
    return f"{n:<52} {v[0]:>8.2f} {v[1]:>8.2f} {v[2]:>8.4f}"

for split, pref in (("VALIDACION", "validation"), ("PRUEBA", "test")):
    print(f"\n{split}{'':<43} {'MAE':>8} {'RMSE':>8} {'R2':>8}")
    base = filas[0][1]
    print(linea("baseline: predecir la media de train",
                (base[f"baseline_media_{pref}_mae"],
                 base[f"baseline_media_{pref}_rmse"],
                 base[f"baseline_media_{pref}_r2"])))
    for nombre, m in filas:
        print(linea(nombre, (m[f"{pref}_mae"], m[f"{pref}_rmse"], m[f"{pref}_r2"])))

print("\nalpha elegido:", {n[:12]: round(m["alpha"], 4) for n, m in filas})
