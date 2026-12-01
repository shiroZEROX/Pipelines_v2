"""
Compara el backbone de la CNN (RedCNN simple vs EfficientNet) con los
mismos splits por escena. La eleccion se hace SOLO con validacion
(val_accuracy media entre semillas, val_loss como desempate). Test se
guarda en un campo aparte para reportar, no para decidir.

    python3 resultados/comparar_backbones.py <config> <semilla> [<semilla> ...]
    python3 resultados/comparar_backbones.py --lista

Cada corrida agrega una linea a resultados/corridas/backbones.jsonl.
"""
import json
import logging
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import torch
import modelos.cnn as c

torch.set_num_threads(3)
logging.getLogger().setLevel(logging.ERROR)

REGIMEN = {"aumento": True, "normalizar_imagenes": True}

CONFIGS = {
    # RedCNN simple: las dos mejores de experimentos_cnn.py (semilla 42)
    "simple_lr3e-4": {**REGIMEN, "backbone": "simple", "tasa_aprendizaje": 3e-4,
                      "epocas": 150, "paciencia": 15},
    "simple_lr1e-4": {**REGIMEN, "backbone": "simple", "tasa_aprendizaje": 1e-4,
                      "epocas": 200, "paciencia": 20},
    # EfficientNet-b0 desde cero
    "eff_b0_lr1e-3": {**REGIMEN, "backbone": "efficientnet_b0",
                      "tasa_aprendizaje": 1e-3, "epocas": 30, "paciencia": 6},
    "eff_b0_lr3e-4": {**REGIMEN, "backbone": "efficientnet_b0",
                      "tasa_aprendizaje": 3e-4, "epocas": 30, "paciencia": 6},
    # EfficientNet-b0 preentrenado en ImageNet
    "eff_b0_pre_lr3e-4": {**REGIMEN, "backbone": "efficientnet_b0", "preentrenado": True,
                          "tasa_aprendizaje": 3e-4, "epocas": 30, "paciencia": 6},
    "eff_b0_pre_lr1e-4": {**REGIMEN, "backbone": "efficientnet_b0", "preentrenado": True,
                          "tasa_aprendizaje": 1e-4, "epocas": 30, "paciencia": 6},
}

# tamano de imagen: sufijo opcional "@128" en el nombre de la config
SALIDA = RAIZ / "resultados" / "corridas" / "backbones.jsonl"


def resolver(nombre):

    base, _, tam = nombre.partition("@")
    cfg = dict(CONFIGS[base])

    if tam:
        cfg["tamano_imagen"] = int(tam)

    return cfg


if __name__ == "__main__":

    if sys.argv[1] == "--lista":
        for n, cfg in CONFIGS.items():
            print(n, cfg)
        raise SystemExit

    nombre = sys.argv[1]
    cfg = resolver(nombre)
    tmp = Path(tempfile.mkdtemp())
    c.RUTA_MODELOS = tmp / "mod"

    for semilla in map(int, sys.argv[2:]):

        c.RUTA_CHECKPOINTS = tmp / f"ck{semilla}"
        t = time.time()
        r = c.entrenar_cnn(cfg, f"bb-{nombre}", semilla)
        m = r["metricas"]
        fila = {
            "config": nombre,
            "hiperparametros": cfg,
            "semilla": semilla,
            "val_accuracy": m["validation_accuracy"],
            "val_loss": m["validation_loss"],
            "epocas_ejecutadas": m["epocas_ejecutadas"],
            "segundos_por_epoca": round(
                sum(h["tiempo_epoca_s"] for h in r["historial"])
                / max(len(r["historial"]), 1), 1),
            "segundos": round(time.time() - t),
            # solo para reportar; la eleccion no lo usa
            "test_accuracy_solo_reporte": m["test_accuracy"],
        }
        with open(SALIDA, "a", encoding="utf-8") as f:
            f.write(json.dumps(fila) + "\n")
        print(fila, flush=True)
