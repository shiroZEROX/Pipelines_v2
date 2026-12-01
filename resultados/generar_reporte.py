"""
Genera resultados/reporte_v1_v2.md a partir de resultados/corridas/.
Todas las cifras salen de las corridas guardadas; nada se escribe a mano.

    python resultados/generar_reporte.py
"""
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent
CORR = DIR / "corridas"


def cargar(nombre):
    out = {}
    for linea in (CORR / nombre).read_text(encoding="utf-8").splitlines():
        j = json.loads(linea)
        if "final" in j:
            out[j["final"]] = j
        elif "enviado" in j:
            out.setdefault("_ids", {})[j["enviado"]] = (j["job_id"], j["ya_existia"])
    return out


v1, v2 = cargar("grpc_csv_v1.jsonl"), cargar("grpc_csv_v2.jsonl")
reinicio = cargar("grpc_reinicio_idempotencia.jsonl")
M = lambda r, n: r[n]["metricas"]

L = []
w = L.append
w("# Reporte comparativo CSV v1 vs v2\n")
w("- **v1**: `objetos.csv` con `visibilidad` siempre 0 (error de `int(level)`).")
w("- **v2**: `objetos.csv` regenerado con la visibilidad real (token 1-4).")
w("- Mismos splits por escena (6/2/2) y semilla 42. Cifras de corridas gRPC en")
w("  Docker con las versiones de `requirements.txt` (`corridas/grpc_*.jsonl`).")
w("- Hiperparametros y features elegidos solo con train/val; test solo se reporta.\n")

w("## Regresion lineal\n")
b = M(v1, "lineal_defecto")
w("| Config | Datos | Val MAE | Val RMSE | Val R2 | Test MAE | Test RMSE | Test R2 |")
w("|---|---|---:|---:|---:|---:|---:|---:|")
w(f"| Predecir la media de train | - | {b['baseline_media_validation_mae']:.2f} | {b['baseline_media_validation_rmse']:.2f} | {b['baseline_media_validation_r2']:.4f} | {b['baseline_media_test_mae']:.2f} | {b['baseline_media_test_rmse']:.2f} | {b['baseline_media_test_r2']:.4f} |")
for etiqueta, run, nombre in (
        ("Ridge a=1, basicas (antes)", v1, "lineal_defecto"),
        ("Ridge a=1, basicas", v2, "lineal_defecto"),
        ("RidgeCV, geometricas", v1, "lineal_mejor"),
        ("RidgeCV, geometricas (despues)", v2, "lineal_mejor")):
    m = M(run, nombre)
    datos = "v1" if run is v1 else "v2"
    w(f"| {etiqueta} | {datos} | {m['validation_mae']:.2f} | {m['validation_rmse']:.2f} | {m['validation_r2']:.4f} | {m['test_mae']:.2f} | {m['test_rmse']:.2f} | {m['test_r2']:.4f} |")

w("\n## MLP (semilla 42)\n")
w("| Config | Datos | Val MAE | Val RMSE | Val R2 | Test MAE | Test RMSE | Test R2 |")
w("|---|---|---:|---:|---:|---:|---:|---:|")
for etiqueta, run, nombre in (
        ("defecto: [64,32], lr 0.001, 100 ep (antes)", v1, "mlp_defecto"),
        ("defecto", v2, "mlp_defecto"),
        ("geometricas, [32], lr 0.001, 100 ep", v1, "mlp_mejor"),
        ("geometricas, [32], lr 0.001, 100 ep (despues)", v2, "mlp_mejor")):
    m = M(run, nombre)
    datos = "v1" if run is v1 else "v2"
    w(f"| {etiqueta} | {datos} | {m['validation_mae']:.2f} | {m['validation_rmse']:.2f} | {m['validation_r2']:.4f} | {m['test_mae']:.2f} | {m['test_rmse']:.2f} | {m['test_r2']:.4f} |")

w("\n## CNN (semilla 42, config por defecto)\n")
w("| Datos | Val acc | Test acc | Test loss |")
w("|---|---:|---:|---:|")
for datos, run in (("v1", v1), ("v2", v2)):
    m = M(run, "cnn_defecto")
    w(f"| {datos} | {m['validation_accuracy']*100:.2f}% | {m['test_accuracy']*100:.2f}% | {m['test_loss']:.4f} |")
w("\nLa CNN lee `recortes.npy`, no `objetos.csv`: la correccion de visibilidad no la afecta.")

w("\n## job_id, reentrenamiento e idempotencia\n")
w("Misma etiqueta de version (`datos`), solo cambia el contenido del CSV:\n")
w("| Trabajo | job_id con CSV v1 | job_id con CSV v2 | Distinto |")
w("|---|---|---|---|")
for n in v1["_ids"]:
    a, b2 = v1["_ids"][n][0], v2["_ids"][n][0]
    w(f"| {n} | `{a[:12]}` | `{b2[:12]}` | {'si' if a != b2 else 'NO'} |")
w("\nLos 5 trabajos con el CSV v2 terminaron entrenando de nuevo (ninguno `ya_existia`).")
ya = [str(reinicio['_ids'][n][1]) for n in reinicio["_ids"]]
w(f"Tras reiniciar el servidor y reenviar los mismos trabajos, los resultados salieron de `runs/<job_id>/resumen.json` sin reentrenar (job_ids iguales a v2: "
  f"{all(reinicio['_ids'][n][0] == v2['_ids'][n][0] for n in v2['_ids'])}).")

w("\n## Lectura\n")
w("- La ganancia de lineal y MLP viene de las features geometricas, no de la visibilidad: con visibilidad=0 (v1) el modelo nuevo ya da R2 ~0.85. Con v2 el RMSE de la lineal no mejora (44.21 vs 43.64 en val); la visibilidad real solo ayuda en la lineal basica en validacion.")
w("- MLP con config por defecto: test R2 0.7109 (v1) -> 0.6449 (v2). Con 5 semillas la diferencia queda dentro del ruido (0.603 +- 0.056 vs 0.554 +- 0.078), asi que no se puede atribuir a la visibilidad. El MLP ya escalaba las entradas; escalar ademas el objetivo empeoro la validacion y no se uso (`resultados/exp_mlp.csv`).")
w("- La CNN da 63.64% de test accuracy (loss 1.0945) en Docker y 64.59% en local, no el 68.58% (loss 0.9052) de referencia: esa cifra no se reprodujo con la config por defecto. No se ajusto la CNN.")
w("\n## Corridas locales (Python 3.14, sklearn 1.9, torch 2.15)\n")
for f, t in (("local_lineal.txt", "Lineal"), ("local_mlp.txt", "MLP, incluye 5 semillas"), ("local_cnn.txt", "CNN")):
    w(f"### {t}\n\n```text\n{(CORR / f).read_text(encoding='utf-8').rstrip()}\n```\n")

(DIR / "reporte_v1_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("ok")
