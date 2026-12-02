"""
Medicion de la reduccion de tiempo. Se corre en la compu (fuera de
docker), solo necesita python, no hace falta instalar nada.

    python resultados/medir.py
    python resultados/medir.py --nodos 1 2 4 --repeticiones 3 --etiqueta v1

Lo que hace:
  1. T_base: corre los 34 trabajos sin el sistema (contenedor "base").
  2. Para 1, 2 y 4 nodos: apaga todo, borra runs/ y checkpoints, toma
     la hora, levanta coordinador + N trabajadores, manda los 34 y
     espera a que terminen. El tiempo incluye el arranque de los
     contenedores, como pide el documento.
  3. Repite cada cosa varias veces y escribe resultados/medicion/reporte_medicion.md
     con promedio, desviacion, % de reduccion y la comparacion de metricas.

Si se corta a medias se puede volver a correr y sigue donde se quedo
(las corridas que ya estan en resultados/medicion/ no se repiten).
Con --de-nuevo se borra todo y empieza otra vez.
"""
import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CARPETA = RAIZ / "resultados" / "medicion"
SEMILLA = 42

# metricas que se comparan contra la corrida base
METRICAS = ("validation_rmse", "validation_r2", "test_rmse", "test_r2",
            "validation_accuracy", "test_accuracy")
TOLERANCIA = 1e-4


def docker(*argumentos, capturar=False):
    comando = ["docker", "compose", *argumentos]
    print("  >", " ".join(comando), flush=True)
    return subprocess.run(comando, cwd=RAIZ, check=True, text=True,
                          capture_output=capturar)


def limpiar():
    # si no se borra, el trabajador encuentra el resultado viejo en runs/
    # y lo regresa sin entrenar, y la medicion sale falsa
    for carpeta in (RAIZ / "runs", RAIZ / "resultados" / "checkpoints"):
        shutil.rmtree(carpeta, ignore_errors=True)
        carpeta.mkdir(parents=True, exist_ok=True)
    estado = RAIZ / "resultados" / "estado_coordinador.json"
    if estado.exists():
        estado.unlink()


def correr_base(rep, etiqueta):
    salida = CARPETA / f"base_{rep}.json"
    if salida.exists():
        print(f"base rep {rep}: ya estaba, se salta")
        return
    print(f"\n=== T_base, repeticion {rep} ===")
    docker("down")
    limpiar()
    docker("--profile", "medir", "run", "--rm", "base",
           "python3", "resultados/correr_base.py", etiqueta, str(SEMILLA),
           f"resultados/medicion/base_{rep}.json")


def correr_distribuido(nodos, rep, etiqueta):
    salida = CARPETA / f"nodos{nodos}_{rep}.json"
    if salida.exists():
        print(f"{nodos} nodos rep {rep}: ya estaba, se salta")
        return
    print(f"\n=== {nodos} nodo(s), repeticion {rep} ===")
    docker("down")
    limpiar()

    inicio = time.time()

    docker("up", "-d", "--wait", "--scale", f"trabajador={nodos}",
           "servidor", "trabajador")

    # manda los 34 y se queda esperando hasta que todos terminan
    proceso = subprocess.Popen(
        ["docker", "compose", "run", "--rm", "cliente", "python3",
         "resultados/enviar_trabajos.py", "referencia", etiqueta, str(SEMILLA)],
        cwd=RAIZ, stdout=subprocess.PIPE, text=True
    )

    trabajos = {}
    for linea in proceso.stdout:
        try:
            dato = json.loads(linea)
        except json.JSONDecodeError:
            continue
        if "final" in dato:
            trabajos[dato["final"]] = {"estado": dato["estado"],
                                       "metricas": dato["metricas"]}
            print(f"  [{len(trabajos)}/34] {dato['estado']} {dato['final'][:70]}",
                  flush=True)

    if proceso.wait() != 0:
        raise SystemExit("fallo el envio de los trabajos, revisa los logs")

    total = round(time.time() - inicio, 2)

    salida.write_text(json.dumps(
        {"nodos": nodos, "tiempo_total": total, "trabajos": trabajos},
        indent=2), encoding="utf-8")

    print(f"{nodos} nodo(s) rep {rep}: {total} s")


def leer(nombre):
    ruta = CARPETA / nombre
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def fila_tiempos(nombre, tiempos, t_base, repeticiones):
    promedio = statistics.mean(tiempos)
    desv = statistics.stdev(tiempos) if len(tiempos) > 1 else 0.0
    if t_base:
        reduccion = f"{(t_base - promedio) / t_base * 100:.1f} %"
    else:
        reduccion = "-"
    reps = " | ".join([f"{t:.1f}" for t in tiempos] + ["-"] * (repeticiones - len(tiempos)))
    return f"| {nombre} | {reps} | {promedio:.1f} | {desv:.1f} | {reduccion} |", promedio


def comparar(base, otro):
    # regresa por modelo: cuantos se compararon, cuantos iguales y la mayor diferencia
    resumen = {}
    for clave, dato in otro["trabajos"].items():
        modelo = clave.split(":")[0]
        r = resumen.setdefault(modelo, {"comparados": 0, "iguales": 0, "max_dif": 0.0})
        referencia = base["trabajos"].get(clave)
        if referencia is None or dato.get("estado", "TERMINADO") != "TERMINADO":
            continue
        r["comparados"] += 1
        difs = [abs(float(dato["metricas"][m]) - float(referencia["metricas"][m]))
                for m in METRICAS
                if m in dato["metricas"] and m in referencia["metricas"]]
        dif = max(difs) if difs else 0.0
        r["max_dif"] = max(r["max_dif"], dif)
        if dif <= TOLERANCIA:
            r["iguales"] += 1
    return resumen


def reporte(nodos_lista, repeticiones):
    bases = [b for b in (leer(f"base_{r}.json") for r in range(1, repeticiones + 1)) if b]
    if not bases:
        print("todavia no hay corridas base")
        return

    encabezado = " | ".join(f"Rep {r}" for r in range(1, repeticiones + 1))
    lineas = [
        "# Reporte de medicion",
        "",
        "Conjunto de referencia: 34 trabajos (8 lineal, 18 MLP, 8 CNN), semilla 42, "
        "misma particion y mismos datos en todas las corridas. Tiempos en segundos.",
        "",
        "reduccion = (T_base - T_distribuido) / T_base x 100",
        "",
        f"| Configuracion | {encabezado} | Promedio | Desviacion | Reduccion |",
        "|---|" + "---|" * repeticiones + "---|---|---|",
    ]

    tiempos_base = [b["tiempo_total"] for b in bases]
    fila, t_base = fila_tiempos("Base (sin sistema)", tiempos_base, None, repeticiones)
    lineas.append(fila)

    for n in nodos_lista:
        corridas = [c for c in (leer(f"nodos{n}_{r}.json") for r in range(1, repeticiones + 1)) if c]
        if corridas:
            fila, _ = fila_tiempos(f"{n} nodo(s)", [c["tiempo_total"] for c in corridas], t_base, repeticiones)
            lineas.append(fila)

    lineas.append("")
    lineas.append("Si una celda tiene - es que esa repeticion todavia no se corre.")

    lineas += ["", "## Metricas contra la corrida base", "",
               f"Se compara cada trabajo contra el mismo trabajo de la base_1 "
               f"(metricas {', '.join(METRICAS)}), tolerancia {TOLERANCIA}.", "",
               "| Corrida | Modelo | Comparados | Iguales | Mayor diferencia |",
               "|---|---|---|---|---|"]

    for n in nodos_lista:
        for r in range(1, repeticiones + 1):
            corrida = leer(f"nodos{n}_{r}.json")
            if not corrida:
                continue
            for modelo, d in sorted(comparar(bases[0], corrida).items()):
                lineas.append(f"| {n} nodo(s) rep {r} | {modelo} | {d['comparados']} | "
                              f"{d['iguales']} | {d['max_dif']:.2e} |")

    destino = CARPETA / "reporte_medicion.md"
    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"\nreporte escrito en {destino}")


def main():
    parser = argparse.ArgumentParser(description="Medicion de T_base y T_distribuido")
    parser.add_argument("--nodos", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--etiqueta", default="v1")
    parser.add_argument("--solo-reporte", action="store_true")
    parser.add_argument("--de-nuevo", action="store_true")
    args = parser.parse_args()

    if args.de_nuevo:
        shutil.rmtree(CARPETA, ignore_errors=True)
    CARPETA.mkdir(parents=True, exist_ok=True)

    if not args.solo_reporte:
        try:
            for rep in range(1, args.repeticiones + 1):
                correr_base(rep, args.etiqueta)
            for n in args.nodos:
                for rep in range(1, args.repeticiones + 1):
                    correr_distribuido(n, rep, args.etiqueta)
        finally:
            docker("down")

    reporte(args.nodos, args.repeticiones)


if __name__ == "__main__":
    main()
