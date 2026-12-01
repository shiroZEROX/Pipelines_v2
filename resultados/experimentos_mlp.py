"""
Busqueda de hiperparametros del MLP. Se elige solo por validacion
(semilla 42); test no se lee. Salida: resultados/exp_mlp.csv

    python resultados/experimentos_mlp.py
"""
import sys, itertools, logging, tempfile, warnings
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import modelos.mlp as m

logging.getLogger().setLevel(logging.ERROR)
tmp = Path(tempfile.mkdtemp())
m.RUTA_CHECKPOINTS = tmp / "ck"
m.RUTA_MODELOS = tmp / "mod"
m.RUTA_DATOS = RAIZ / "datos" / "procesados" / "objetos.csv"

filas = []
for esc, car, lr, capas, ep in itertools.product(
        [False, True], ["basicas", "geometricas"],
        [0.001, 0.01], [[32], [64, 32]], [100, 300]):
    cfg = {"escalar_objetivo": esc, "caracteristicas": car,
           "tasa_aprendizaje": lr, "capas_ocultas": capas, "epocas": ep}
    r = m.entrenar_mlp(cfg, "exp-mlp", 42)["metricas"]
    filas.append({**cfg, "capas_ocultas": str(capas),
                  "val_mae": r["validation_mae"], "val_rmse": r["validation_rmse"],
                  "val_r2": r["validation_r2"]})
    m.RUTA_CHECKPOINTS = tmp / f"ck{len(filas)}"   # sin reanudar de otra config

df = pd.DataFrame(filas).sort_values("val_rmse")
df.to_csv(RAIZ / "resultados" / "exp_mlp.csv", index=False)
print(df.head(10).round(3).to_string(index=False))
print("\nmejor sin escalar objetivo ni geometricas:")
print(df[(~df.escalar_objetivo) & (df.caracteristicas == "basicas")].head(3).round(3).to_string(index=False))
