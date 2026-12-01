# Reporte comparativo CSV v1 vs v2

- **v1**: `objetos.csv` con `visibilidad` siempre 0 (error de `int(level)`).
- **v2**: `objetos.csv` regenerado con la visibilidad real (token 1-4).
- Mismos splits por escena (6/2/2) y semilla 42. Cifras de corridas gRPC en
  Docker con las versiones de `requirements.txt` (`corridas/grpc_*.jsonl`).
- Hiperparametros y features elegidos solo con train/val; test solo se reporta.

## Regresion lineal

| Config | Datos | Val MAE | Val RMSE | Val R2 | Test MAE | Test RMSE | Test R2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Predecir la media de train | - | 72.76 | 116.11 | -0.0428 | 80.44 | 152.46 | -0.0212 |
| Ridge a=1, basicas (antes) | v1 | 105.45 | 144.52 | -0.6155 | 109.58 | 193.43 | -0.6437 |
| Ridge a=1, basicas | v2 | 101.53 | 141.97 | -0.5589 | 114.77 | 196.04 | -0.6883 |
| RidgeCV, geometricas | v1 | 21.56 | 43.64 | 0.8527 | 21.35 | 57.04 | 0.8571 |
| RidgeCV, geometricas (despues) | v2 | 21.44 | 44.21 | 0.8488 | 21.33 | 58.04 | 0.8520 |

## MLP (semilla 42)

| Config | Datos | Val MAE | Val RMSE | Val R2 | Test MAE | Test RMSE | Test R2 |
|---|---|---:|---:|---:|---:|---:|---:|
| defecto: [64,32], lr 0.001, 100 ep (antes) | v1 | 37.20 | 107.60 | 0.1044 | 28.74 | 81.12 | 0.7109 |
| defecto | v2 | 36.13 | 107.84 | 0.1005 | 31.20 | 89.91 | 0.6449 |
| geometricas, [32], lr 0.001, 100 ep | v1 | 24.74 | 48.89 | 0.8152 | 23.02 | 63.46 | 0.8231 |
| geometricas, [32], lr 0.001, 100 ep (despues) | v2 | 22.98 | 46.64 | 0.8317 | 21.69 | 59.10 | 0.8465 |

## CNN (semilla 42, config por defecto)

| Datos | Val acc | Test acc | Test loss |
|---|---:|---:|---:|
| v1 | 79.96% | 63.64% | 1.0945 |
| v2 | 79.96% | 63.64% | 1.0945 |

La CNN lee `recortes.npy`, no `objetos.csv`: la correccion de visibilidad no la afecta.

## job_id, reentrenamiento e idempotencia

Misma etiqueta de version (`datos`), solo cambia el contenido del CSV:

| Trabajo | job_id con CSV v1 | job_id con CSV v2 | Distinto |
|---|---|---|---|
| lineal_defecto | `48b13923136b` | `5cb362c87011` | si |
| lineal_mejor | `321ecba015f2` | `3f6e542ca99c` | si |
| mlp_defecto | `bbb58c8bb880` | `30433566a470` | si |
| mlp_mejor | `abcfee217c8c` | `808c9add3429` | si |
| cnn_defecto | `a7d6677efe7b` | `ed3d396dcf83` | si |

Los 5 trabajos con el CSV v2 terminaron entrenando de nuevo (ninguno `ya_existia`).
Tras reiniciar el servidor y reenviar los mismos trabajos, los resultados salieron de `runs/<job_id>/resumen.json` sin reentrenar (job_ids iguales a v2: True).

## Lectura

- La ganancia de lineal y MLP viene de las features geometricas, no de la visibilidad: con visibilidad=0 (v1) el modelo nuevo ya da R2 ~0.85. Con v2 el RMSE de la lineal no mejora (44.21 vs 43.64 en val); la visibilidad real solo ayuda en la lineal basica en validacion.
- MLP con config por defecto: test R2 0.7109 (v1) -> 0.6449 (v2). Con 5 semillas la diferencia queda dentro del ruido (0.603 +- 0.056 vs 0.554 +- 0.078), asi que no se puede atribuir a la visibilidad. El MLP ya escalaba las entradas; escalar ademas el objetivo empeoro la validacion y no se uso (`resultados/exp_mlp.csv`).
- La CNN da 63.64% de test accuracy (loss 1.0945) en Docker y 64.59% en local, no el 68.58% (loss 0.9052) de referencia: esa cifra no se reprodujo con la config por defecto. No se ajusto la CNN.

## Corridas locales (Python 3.14, sklearn 1.9, torch 2.15)

### Lineal

```text
VALIDACION                                                 MAE     RMSE       R2
baseline: predecir la media de train                    72.76   116.11  -0.0428
ANTES  csv v1 (visibilidad=0), ridge a=1, basicas      105.45   144.52  -0.6155
csv v2 (visibilidad real), ridge a=1, basicas          101.53   141.97  -0.5589
DESPUES csv v2, RidgeCV, geometricas                    21.44    44.21   0.8488
csv v2, ElasticNetCV, geometricas                       21.43    44.20   0.8489
PRUEBA                                                 MAE     RMSE       R2
baseline: predecir la media de train                    80.44   152.46  -0.0212
ANTES  csv v1 (visibilidad=0), ridge a=1, basicas      109.58   193.43  -0.6437
csv v2 (visibilidad real), ridge a=1, basicas          114.77   196.04  -0.6883
DESPUES csv v2, RidgeCV, geometricas                    21.33    58.04   0.8520
csv v2, ElasticNetCV, geometricas                       21.32    58.00   0.8522
alpha elegido: {'ANTES  csv v': 1.0, 'csv v2 (visi': 1.0, 'DESPUES csv ': 562.3413, 'csv v2, Elas': 0.0853}
```

### MLP, incluye 5 semillas

```text
semilla 42                                  val R2 val RMSE test MAE test RMSE test R2
ANTES  csv v1, config por defecto           0.1044   107.60    28.74     81.12  0.7109
csv v2, config por defecto                  0.1005   107.84    31.20     89.91  0.6449
csv v2, solo escalar objetivo               0.0662   109.88    37.32     82.76  0.6991
DESPUES csv v2, features geometricas        0.8317    46.64    21.69     59.10  0.8465

estabilidad, semillas 0-4 (media ± desv.)
ANTES  csv v1, config por defecto          val_r2 0.171±0.142  test_r2 0.603±0.056  test_rmse 94.890±6.617
csv v2, config por defecto                 val_r2 0.257±0.089  test_r2 0.554±0.078  test_rmse 100.321±9.366
DESPUES csv v2, features geometricas       val_r2 0.825±0.003  test_r2 0.844±0.005  test_rmse 59.626±0.937
```

### CNN

```text
{'modelo': 'CNN', 'filtros': 16, 'tasa_aprendizaje': 0.001, 'tamano_imagen': 64, 'epocas': 50, 'batch_size': 32, 'validation_loss': 0.5266, 'validation_accuracy': 0.8059, 'test_loss': 1.079, 'test_accuracy': 0.6459, 'registros_entrenamiento': 3814, 'registros_validacion': 943, 'registros_prueba': 627, 'semilla': 42, 'version_datos': 'cmp-cnn'} 126s
```

