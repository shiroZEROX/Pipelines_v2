"""
CNN con la config por defecto y semilla 42 sobre el recortes.npy
regenerado. La CNN no usa objetos.csv (solo recortes.npy).

    python resultados/comparar_cnn.py
"""
import sys, logging, tempfile, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import modelos.cnn as c

logging.getLogger().setLevel(logging.ERROR)
tmp = Path(tempfile.mkdtemp())
c.RUTA_MODELOS = tmp / "mod"
c.RUTA_CHECKPOINTS = tmp / "ck"
t = time.time()
r = c.entrenar_cnn({}, "cmp-cnn", 42)["metricas"]
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
       if not isinstance(v, (list, dict))}, f"{time.time()-t:.0f}s")
