"""
Busqueda de hiperparametros de la CNN (semilla 42). Solo se guardan
metricas de entrenamiento/validacion; test no se registra ni se usa.

    python resultados/experimentos_cnn.py <indice> [<indice> ...]

Cada config agrega una linea a resultados/corridas/exp_cnn.jsonl.
"""
import sys, json, logging, tempfile, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import torch
import modelos.cnn as c

torch.set_num_threads(3)
logging.getLogger().setLevel(logging.ERROR)

ES = {"epocas": 150, "paciencia": 15}
CONFIGS = [
    {},                                                     # 0 referencia
    {"normalizar_imagenes": True},                          # 1
    {"aumento": True},                                      # 2
    {"aumento": True, "normalizar_imagenes": True},         # 3
    {"normalizar_imagenes": True, "tasa_aprendizaje": 3e-4, "epocas": 100},   # 4
    {"aumento": True, "normalizar_imagenes": True, "tasa_aprendizaje": 3e-4, **ES},  # 5
    {"aumento": True, "normalizar_imagenes": True, **ES},   # 6
    {"normalizar_imagenes": True, "tasa_aprendizaje": 3e-4, **ES},            # 7
    {"aumento": True, "normalizar_imagenes": True, "tasa_aprendizaje": 3e-4, "filtros": 32, **ES},  # 8
    {"aumento": True, "normalizar_imagenes": True, "tasa_aprendizaje": 1e-4, "epocas": 200, "paciencia": 20},  # 9
]

if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp())
    c.RUTA_MODELOS = tmp / "mod"
    salida = RAIZ / "resultados" / "corridas" / "exp_cnn.jsonl"
    for i in map(int, sys.argv[1:]):
        c.RUTA_CHECKPOINTS = tmp / f"ck{i}"
        t = time.time()
        m = c.entrenar_cnn(CONFIGS[i], f"exp-cnn-{i}", 42)["metricas"]
        fila = {"indice": i, "config": CONFIGS[i],
                "val_accuracy": m["validation_accuracy"], "val_loss": m["validation_loss"],
                "epocas_ejecutadas": m["epocas_ejecutadas"], "segundos": round(time.time() - t)}
        with open(salida, "a", encoding="utf-8") as f:
            f.write(json.dumps(fila) + "\n")
        print(fila, flush=True)
