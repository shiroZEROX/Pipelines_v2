"""
MLP antes/despues con la misma semilla 42, mas 5 semillas (0-4) solo
como medida de estabilidad. La config final se eligio por validacion.

    python resultados/comparar_mlp.py
"""
import sys, logging, tempfile, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import modelos.mlp as m

logging.getLogger().setLevel(logging.ERROR)
tmp = Path(tempfile.mkdtemp())
m.RUTA_MODELOS = tmp / "mod"
PROC = RAIZ / "datos" / "procesados"

MEJOR = {"caracteristicas": "geometricas", "tasa_aprendizaje": 0.001,
         "capas_ocultas": [32], "epocas": 100}
CASOS = [
    ("ANTES  csv v1, config por defecto", "objetos_v1.csv", {}),
    ("csv v2, config por defecto", "objetos.csv", {}),
    ("csv v2, solo escalar objetivo", "objetos.csv", {"escalar_objetivo": True}),
    ("DESPUES csv v2, features geometricas", "objetos.csv", MEJOR),
]
n = 0
def correr(csv, cfg, semilla):
    global n
    n += 1
    m.RUTA_DATOS = PROC / csv
    m.RUTA_CHECKPOINTS = tmp / f"ck{n}"
    return m.entrenar_mlp(cfg, f"cmp{n}", semilla)["metricas"]

print(f"{'semilla 42':<42}{'val R2':>8}{'val RMSE':>9}{'test MAE':>9}{'test RMSE':>10}{'test R2':>8}")
for nombre, csv, cfg in CASOS:
    r = correr(csv, cfg, 42)
    print(f"{nombre:<42}{r['validation_r2']:>8.4f}{r['validation_rmse']:>9.2f}"
          f"{r['test_mae']:>9.2f}{r['test_rmse']:>10.2f}{r['test_r2']:>8.4f}")

print("\nestabilidad, semillas 0-4 (media ± desv.)")
for nombre, csv, cfg in (CASOS[0], CASOS[1], CASOS[3]):
    rs = [correr(csv, cfg, s) for s in range(5)]
    f = lambda k: f"{np.mean([r[k] for r in rs]):.3f}±{np.std([r[k] for r in rs]):.3f}"
    print(f"{nombre:<42} val_r2 {f('validation_r2')}  test_r2 {f('test_r2')}  test_rmse {f('test_rmse')}")
